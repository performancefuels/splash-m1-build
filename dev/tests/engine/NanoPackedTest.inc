// Included by hybrid_text_metal_test.mm inside the test namespace.
void packedRows(MetalBackend &backend) {
  constexpr uint32_t width = WIDE_WIDTH, vocab = 4;
  const auto ids = zeros(backend, 3 * 4);
  const uint32_t order[] = {3, 0, 3};
  std::memcpy(ids.contents(), order, sizeof(order));
  for (uint32_t precision : {4u, 8u}) {
    const uint32_t codeBytes = width * vocab * precision / 8;
    auto table = zeros(backend, codeBytes + width * vocab / 16);
    auto *q = static_cast<uint8_t *>(table.contents());
    auto *sc = reinterpret_cast<uint16_t *>(q + codeBytes);
    for (uint32_t i = 0; i < vocab * width; ++i) {
      sc[i / 32] = roundBfloat16(float(1 + (i / 32) % 5) / 8);
      const int v = int(i % 13) - 6;
      if (precision == 4) q[i / 2] |= (v + 8) << (4 * (i % 2));
      else q[i] = static_cast<uint8_t>(v);
    }
    auto out = zeros(backend, 3 * width * 2 + 2), seq = zeros(backend, 3 * 4);
    bits(out)[3 * width] = 0x5a5a;
    CommandGraph g;
    g.add("nano_gather", {ids, table, out, seq}, std::array<uint32_t, 2>{precision, codeBytes}, {width / 256, 3, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    for (uint32_t r = 0; r < 3; ++r) {
      require(static_cast<uint32_t *>(seq.contents())[r] == r, "incorrect local MTP row");
      for (uint32_t c = 0; c < width; ++c) {
        const uint32_t i = order[r] * width + c;
        require(bits(out)[r * width + c] == roundBfloat16((int(i % 13) - 6) * widenBfloat16(sc[i / 32])),
                "packed token value or scale mismatch");
      }
    }
    require(bits(out)[3 * width] == 0x5a5a, "packed embedding tail overwrite");
  }
  constexpr uint32_t in = 256, out = 256, n = in * out;
  splash::ops::HybridText text(backend, 1024, 8192);
  auto x = zeros(backend, 128 * in * 2), y = zeros(backend, 128 * out * 2);
  for (uint32_t r = 0; r < 37; ++r) bits(x)[r * in + (r * 7 % in)] = roundBfloat16(1);
  for (uint32_t precision : {4u, 6u}) {
    auto codes = zeros(backend, n * precision / 8), scales = zeros(backend, n / 16);
    auto *q = static_cast<uint8_t *>(codes.contents());
    const int bias = 1 << (precision - 1);
    for (uint32_t i = 0; i < n; ++i) {
      const int v = int(i % (2 * bias - 1)) + 1;
      q[i / 2] |= (v & 15) << ((i % 2) * 4);
      if (precision == 6) q[n / 2 + i / 4] |= (v >> 4) << ((i % 4) * 2);
      bits(scales)[i / 32] = roundBfloat16((1 + (i / 32) % 3) / 32.f);
    }
    for (uint32_t rows : {1u, 4u, 7u, 37u}) {
      CommandGraph g;
      const auto ep = rows == 4 ? splash::ops::TextEpilogue::Relu2 : splash::ops::TextEpilogue::None;
      text.project(g, {codes, out, in, scales, precision}, x, y, rows, false, ep);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      for (uint32_t r = 0; r < rows; ++r) for (uint32_t c = 0; c < out; ++c) {
        const uint32_t i = c * in + (r * 7 % in);
        float expected = (int(i % (2 * bias - 1)) + 1 - bias) * widenBfloat16(bits(scales)[i / 32]);
        if (rows == 4) {
          const float v = 16.f * std::tanh(std::max(0.f, expected) / 16.f);
          expected = v * v;
        }
        require(std::abs(widenBfloat16(bits(y)[r * out + c]) - expected) <= 0.005f * std::abs(expected),
                "packed FFN projection or activation mismatch");
      }
    }
  }
  std::cout << "packed embedding and FFN probes passed\n";
}
