#include "model/ExpertBankFile.hpp"

#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::model {
namespace {

constexpr std::string_view kArchitecture = "splash-expert-banks";
// The GGUF value type of an array (GgufMetadata::types).
constexpr uint32_t kGgufArray = 9;
constexpr std::array<const char *, 3> kProjections{"gate", "up", "down"};

bool number(std::string_view text, uint32_t &value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return !text.empty() && error == std::errc() && end == text.data() + text.size();
}

// blk.<block>.bank.<ordinal>.<rest>.
struct BankName final {
  uint32_t block = 0, ordinal = 0;
  std::string_view rest;
};
std::optional<BankName> bankName(std::string_view name) {
  if (!name.starts_with("blk.")) return std::nullopt;
  name.remove_prefix(4);
  BankName result;
  const size_t block = name.find('.');
  if (block == std::string_view::npos || !number(name.substr(0, block), result.block)) return std::nullopt;
  name.remove_prefix(block + 1);
  if (!name.starts_with("bank.")) return std::nullopt;
  name.remove_prefix(5);
  const size_t ordinal = name.find('.');
  if (ordinal == std::string_view::npos || !number(name.substr(0, ordinal), result.ordinal)) return std::nullopt;
  result.rest = name.substr(ordinal + 1);
  return result;
}

// The formats a bank's rows may be: a GGUF type's own planes, not a float tensor's rows and not a format a
// loader builds (NVFP4's, MLX's), whose rows the image writer does not take as GGUF rows.
bool bankFormat(uint32_t format) {
  return format < GGUF_FMT_COUNT && !quant_loader_format(format) && format != GGUF_FMT_BF16 && format != GGUF_FMT_F16;
}

} // namespace

ExpertBankFile::ExpertBankFile(const std::filesystem::path &path) : file_(std::vector<std::filesystem::path>{path}) {}

std::shared_ptr<const ExpertBankFile> ExpertBankFile::fromEnvironment(ops::MoeShape shape, uint32_t blocks) {
  const char *path = std::getenv(kExpertBanksEnvironment);
  if (!path || !*path) return nullptr;
  return open(path, shape, blocks);
}

std::shared_ptr<const ExpertBankFile> ExpertBankFile::open(const std::filesystem::path &path, ops::MoeShape shape,
                                                           uint32_t blocks) {
  std::shared_ptr<ExpertBankFile> result(new ExpertBankFile(path));
  const GgufFile &gguf = result->file_.file();
  const std::string where = path.string();
  if (gguf.metadata().architecture() != kArchitecture)
    throw GgufError(where + " is not an expert bank file: its general.architecture is not " +
                    std::string(kArchitecture));
  struct Found final {
    uint32_t block = 0, ordinal = 0;
    std::vector<uint32_t> experts;
  };
  std::vector<Found> found;
  for (const auto &[key, type] : gguf.metadata().types) {
    if (key.starts_with("general.")) continue;
    const std::optional<BankName> name = bankName(key);
    if (!name || name->rest != "ids") throw GgufError(where + " holds a key no bank names: " + key);
    const std::optional<std::span<const double>> ids = gguf.numericArray(key);
    if (type != kGgufArray || !ids || ids->empty() || ids->size() > (1u << MOE_BANK_LOCAL_BITS))
      throw GgufError(key + " is not an array of 1 to " + std::to_string(1u << MOE_BANK_LOCAL_BITS) + " ids");
    if (name->block >= blocks || name->ordinal >= MOE_BANKS)
      throw std::invalid_argument(key + " names a block or bank the store does not have (" + std::to_string(blocks) +
                                  " blocks of up to " + std::to_string(MOE_BANKS) + " banks)");
    Found bank{name->block, name->ordinal, {}};
    for (const double value : *ids) {
      if (!(value >= 0 && value < shape.experts) || value != static_cast<uint32_t>(value))
        throw std::invalid_argument(key + " names an expert the block does not have");
      bank.experts.push_back(static_cast<uint32_t>(value));
    }
    found.push_back(std::move(bank));
  }
  if (found.empty()) throw GgufError(where + " holds no bank");
  std::ranges::sort(found, {}, [](const Found &bank) { return std::pair{bank.block, bank.ordinal}; });
  // Banks 0, then 1, of a block, and no expert twice in a block.
  std::vector<uint8_t> named;
  for (size_t at = 0; at < found.size(); ++at) {
    const bool first = !at || found[at - 1].block != found[at].block;
    if (found[at].ordinal != (first ? 0 : found[at - 1].ordinal + 1))
      throw GgufError("block " + std::to_string(found[at].block) + "'s banks are not 0, then 1");
    if (first) named.assign(shape.experts, 0);
    for (const uint32_t expert : found[at].experts)
      if (named[expert]++)
        throw GgufError("block " + std::to_string(found[at].block) + " names expert " + std::to_string(expert) +
                        " twice");
  }

  std::set<std::string, std::less<>> read;
  const uint64_t hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  for (Found &bank : found) {
    const std::string prefix = "blk." + std::to_string(bank.block) + ".bank." + std::to_string(bank.ordinal) + ".";
    const uint64_t count = bank.experts.size();
    ExpertBankPlan plan;
    plan.block = bank.block;
    plan.bank.experts = std::move(bank.experts);
    plan.image.name = "bank-" + std::to_string(plan.block) + "-" + std::to_string(bank.ordinal);
    plan.image.layer = plan.block;
    uint64_t cursor = 0;
    const auto section = [&](uint64_t bytes) {
      const uint64_t start = alignWeightOffset(cursor);
      cursor = start + bytes;
      return start;
    };
    for (size_t z = 0; z < 3; ++z) {
      const GgufTensor &tensor = gguf.require(prefix + kProjections[z]);
      read.insert(tensor.name);
      // [inputs, an expert's rows, the experts] as the cold experts' rows: gate and up take the hidden size in and
      // the intermediate out, down the reverse.
      const uint64_t columns = z == 2 ? intermediate : hidden, rows = z == 2 ? hidden : intermediate;
      if (tensor.dims != std::vector<uint64_t>{columns, rows, count})
        throw GgufError(tensor.name + " is not [" + std::to_string(columns) + ", " + std::to_string(rows) + ", " +
                        std::to_string(count) + "]: the shape of the bank's experts");
      const uint32_t format = gguf_format_of(tensor.type);
      if (!bankFormat(format))
        throw GgufError(tensor.name + " is of " + ggmlTypeName(tensor.type) + ", which no bank holds");
      const QuantFormat &layout = kQuantFormats[format];
      if ((rows * count) % QUANT_TILE_ROWS || columns % ggufColumnUnit(layout))
        throw GgufError(tensor.name + " is not whole plane tiles of " + layout.name);
      plan.bank.formats[z] = format;
      gguf::Repack repack;
      repack.format = format;
      repack.rows = rows * count;
      repack.columns = columns;
      repack.sources.push_back({tensor.name, tensor.type, tensor.offset, rows * count, ggufRowBytes(layout, columns),
                                {}, &gguf.source(tensor.file)});
      const GgufPlaneBytes bytes = ggufPlaneBytes(layout, repack.rows, columns);
      if (!bytes.plane0 || !bytes.meta) throw GgufError(tensor.name + " is of a format with no plane or meta bytes");
      repack.plane0 = section(bytes.plane0);
      repack.plane1 = bytes.plane1 ? section(bytes.plane1) : 0;
      repack.meta = section(bytes.meta);
      plan.planes[z] = {ExpertBankPlan::Plane{repack.plane0, bytes.plane0}, {repack.plane1, bytes.plane1},
                        {repack.meta, bytes.meta}};
      plan.image.repacks.push_back(std::move(repack));
    }
    plan.image.bytes = plan.image.residentBytes = alignWeightOffset(cursor);
    result->bytes_ += plan.image.bytes;
    result->plans_.push_back(std::move(plan));
  }
  for (const GgufTensor &tensor : gguf.tensors())
    if (!read.contains(tensor.name)) throw GgufError(where + " holds a tensor no bank reads: " + tensor.name);
  return result;
}

std::array<int64_t, 5> ExpertBankFile::identity() const noexcept { return file_.file().source().identity(); }

void ExpertBankFile::write(metal::MetalBackend &backend, const ExpertBankPlan &plan,
                           const metal::MetalBuffer &image) const {
  file_.checkUnchanged();
  writeGgufImage(backend, image, plan.image);
  file_.checkUnchanged();
}

} // namespace splash::model
