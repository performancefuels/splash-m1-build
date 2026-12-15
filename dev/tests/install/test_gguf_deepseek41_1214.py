"""DeepSeek-V4.1-Flash-1214's GGUFs as
AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF (revision
9868d0a998a8ab2e23864e1e1fdb330b4f56cbda) splits its IQ2_XXS files: seven
parts under the split's own names, the first of the metadata and no tensor,
the second the output projection, the third the Engram tables and the last
four the blocks, whose routed experts' projections are IQ1_M, IQ2_XXS or
IQ2_XS by layer beside F32 routers. Their metadata (but the tokenizer's
arrays, the token map's 129280 entries and the chat template, which is
dev/tests/fixtures/chat_templates/deepseek41-1214.jinja) and the tensor table
of the seven parts in their order, read from the files' headers, are fixtures
(gguf-metadata-1214.json and gguf-tensors-1214-IQ2_XXS.json in
dev/tests/fixtures/model-configs/deepseek-v4.1-flash). The release they were
made from, deepseek-ai/DeepSeek-V4.1-Flash-1214 (revision
1589ebaad349c28fa53ee02584ff0b48c1728522), states 1017's config.json byte for
byte, that directory's. test_gguf_deepseek41.py holds 1017's files, whose
variants share their last part."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests import fixture_files
from dev.tests.install import test_gguf_deepseek41 as release_1017
from dev.tests.installer_fixtures import CONFIGS, DEEPSEEK
from install import assembly, gguf, local, models, upstream

FIXTURES = CONFIGS / DEEPSEEK.name.lower()
TEMPLATE = (CONFIGS.parent / "chat_templates/deepseek41-1214.jinja").read_text()
# The tensors each of the seven parts holds, of the 1043 in their order.
PARTS = (0, 2, 1, 309, 290, 275, 166)
NAMES = [
    f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-{part:05d}-of-00007.gguf"
    for part in range(1, len(PARTS) + 1)
]
# The third part, the Engram tables.
TABLES = 2


def header_values():
    """The first file's metadata: the fixture's and its embedded template,
    with the tokenizer and the token map test_gguf_deepseek41's files have."""
    metadata = json.loads((FIXTURES / "gguf-metadata-1214.json").read_text())
    return (
        release_1017.header_values() | metadata | {"tokenizer.chat_template": TEMPLATE}
    )


def tensor_table():
    """The real files' tensors: name, extents and type, in their order."""
    return release_1017.tensor_table("gguf-tensors-1214-IQ2_XXS.json")


class DeepSeek41SevenPartTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, values, name="first.gguf"):
        return gguf.Metadata(
            fixture_files.write_gguf(self.root / name, values), tensors=True
        )

    def write_parts(self, directory, values=None):
        """The seven files in directory, each of its PARTS of the tensors and
        the split.* keys of its place, the first of the metadata (`values`, or
        the real files'); their paths."""
        directory.mkdir(parents=True)
        table = tensor_table()
        values = header_values() if values is None else values
        paths, at = [], 0
        for number, (name, count) in enumerate(zip(NAMES, PARTS, strict=True)):
            split = {
                "split.no": number,
                "split.count": len(PARTS),
                "split.tensors.count": len(table),
            }
            paths.append(
                fixture_files.write_gguf(
                    directory / name,
                    (values if number == 0 else {}) | split,
                    [
                        (tensor, extents, kind, b"")
                        for tensor, extents, kind in table[at : at + count]
                    ],
                )
            )
            at += count
        return paths

    def prepare(self, target):
        """The directory target prepares as, the engine's check of its
        headers left out, and the check's mock."""
        with (
            mock.patch.object(
                upstream, "check_model", return_value=DEEPSEEK
            ) as checked,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            prepared = local.prepare_local_model(target, models_dir=self.root / "m")
        return prepared, checked

    def check(self, directory):
        """The family the engine's check finds in the split files' headers in
        directory, as it reads them where an installation keeps them."""
        config = self.root / "config.json"
        config.write_bytes(
            models.json_bytes(
                gguf.model_config(gguf.Metadata(directory / NAMES[0], tensors=True))
            )
        )
        return upstream.check_model("gguf", "none", config, gguf_headers=directory)

    def test_its_header_derives_the_configuration_1017_s_does(self):
        self.assertEqual(
            gguf.model_config(self.metadata(header_values())),
            gguf.model_config(self.metadata(release_1017.header_values(), "1017.gguf")),
        )

    def test_a_header_without_its_token_map_is_refused(self):
        # The Engram hash reads a compressed id of every token of the
        # vocabulary, which the engine would miss only as it loads the
        # tables.
        whole = header_values()
        key = "deepseek41.engram.token_map"
        absent = {name: value for name, value in whole.items() if name != key}
        for case, values in (
            ("absent", absent),
            ("short", whole | {key: whole[key][:-1]}),
            ("long", whole | {key: [*whole[key], 0]}),
            ("fractions", whole | {key: [0.5] * len(whole[key])}),
            ("text", whole | {key: "none"}),
        ):
            with self.subTest(case=case):
                with self.assertRaisesRegex(
                    models.ModelError, r"deepseek41\.engram\.token_map"
                ):
                    gguf.model_config(self.metadata(values))

    def test_the_seven_parts_prepare_from_any_of_them_without_a_draft(self):
        directory = self.root / "DeepSeek-V4.1-Flash-1214-GGUF"
        paths = self.write_parts(directory)
        # Its first part, the Engram tables, a part of blocks and the
        # directory select the same seven files.
        for target in (paths[0], paths[TABLES], paths[5], directory):
            with self.subTest(target=target.name):
                prepared, _ = self.prepare(target)
                record = assembly.verify(prepared)
                self.assertEqual(record["family"], "DeepSeek-V4.1-Flash")
                self.assertEqual(
                    record["sources"]["draft"],
                    {"repo": models.NO_DRAFT, "revision": None},
                )
                self.assertEqual(
                    sorted(
                        name
                        for name in record["files"]
                        if name.startswith(("target/", "draft/", "engram/"))
                    ),
                    ["target/" + name for name in NAMES],
                )
                # Each part is linked where the engine reads it, none copied.
                for name, path in zip(NAMES, paths, strict=True):
                    link = prepared / "target" / name
                    self.assertTrue(link.is_symlink(), name)
                    self.assertEqual(link.resolve(), path.resolve())

    def test_a_part_kept_elsewhere_prepares_through_its_link(self):
        # The Engram tables, 110 GB of the 249, may lie on another volume, a
        # link to them beside the other parts.
        directory = self.root / "pack"
        paths = self.write_parts(directory)
        elsewhere = self.root / "volume" / NAMES[TABLES]
        elsewhere.parent.mkdir()
        paths[TABLES].rename(elsewhere)
        paths[TABLES].symlink_to(elsewhere)
        for target in (paths[0], paths[TABLES], directory):
            with self.subTest(target=target.name):
                prepared, _ = self.prepare(target)
                self.assertEqual(
                    (prepared / "target" / NAMES[TABLES]).resolve(),
                    elsewhere.resolve(),
                )
                self.assertEqual(
                    sum(
                        name.startswith("target/")
                        for name in assembly.verify(prepared)["files"]
                    ),
                    len(NAMES),
                )

    def test_a_missing_part_is_refused_before_the_engine_s_check(self):
        directory = self.root / "pack"
        paths = self.write_parts(directory)
        paths[TABLES].unlink()
        for target in (paths[0], paths[4], directory):
            with self.subTest(target=target.name):
                with mock.patch.object(upstream, "check_model") as checked:
                    with self.assertRaisesRegex(
                        models.ModelError,
                        "is incomplete: .*-00002-of-00007.gguf, .*-00004-of-00007.gguf",
                    ):
                        local.prepare_local_model(target, models_dir=self.root / "m")
                checked.assert_not_called()

    def test_the_engine_plans_every_tensor_of_the_seven_parts(self):
        # A first part without a tensor, the Engram tables in the third, and
        # IQ1_M, IQ2_XXS and IQ2_XS experts beside F32 routers.
        directory = self.root / "target"
        self.write_parts(directory)
        self.assertIs(self.check(directory), DEEPSEEK)

    def test_the_engine_refuses_parts_out_of_their_places(self):
        # The Engram tables under the fourth part's name, and that part's
        # blocks under the third's.
        directory = self.root / "target"
        paths = self.write_parts(directory)
        spare = directory / "spare"
        paths[TABLES].rename(spare)
        paths[TABLES + 1].rename(paths[TABLES])
        spare.rename(paths[TABLES + 1])
        with self.assertRaisesRegex(
            models.ModelError, "-00003-of-00007.gguf is out of order"
        ):
            self.check(directory)

    def test_deepseek41v_mmproj_derives_vision_and_processor_configs(self):
        vision = self.metadata(
            {
                "general.architecture": "clip",
                "clip.projector_type": "deepseek41v",
                "clip.use_silu": True,
                "clip.vision.block_count": 32,
                "clip.vision.embedding_length": 1024,
                "clip.vision.attention.head_count": 16,
                "clip.vision.feed_forward_length": 2816,
                "clip.vision.patch_size": 14,
                "clip.vision.projector.scale_factor": 3,
                "clip.vision.projection_dim": 5120,
                "clip.vision.image_min_pixels": 295936,
                "clip.vision.image_mean": [0.5, 0.5, 0.5],
                "clip.vision.image_std": [0.5, 0.5, 0.5],
            },
            "mmproj.gguf",
        )
        vcfg = gguf.vision_config(vision)
        self.assertEqual(vcfg["model_type"], "deepseek_v41_vision")
        self.assertEqual((vcfg["patch_size"], vcfg["downsample_ratio"]), (14, 3))
        pcfg = gguf.processor_config(vision)
        self.assertEqual(
            pcfg,
            {
                "patch_size": 14,
                "merge_size": 3,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            },
        )
        upstream._validate_processor(pcfg, DEEPSEEK)


if __name__ == "__main__":
    unittest.main()
