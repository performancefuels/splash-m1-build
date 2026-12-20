"""DeepSeek-V4.1-Flash image preparation (server/images.py prepare_deepseek41)
against DeepSeek's reference processor (inference/image_processor.py), and
multimodal chat/messages placeholder widening with DEEPSEEK."""

import base64
import io
import math
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin

from dev.tests import native_peer
from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_deepseek_format import (
    DEEPSEEK_IMAGE,
    deepseek_format,
    deepseek_tokenizer,
)
from server import images
from server import protocol as wire


def encoded(image, fmt="PNG"):
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def pattern(width, height, mode="RGB", seed=0):
    channels = {"RGB": 3, "RGBA": 4, "LA": 2}[mode]
    values = np.random.default_rng(seed).integers(
        0, 256, (height, width, channels), dtype=np.uint8
    )
    return Image.fromarray(values, mode)


def reference_prepare(image):
    """Exact port of deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/image_processor.py."""
    p, r, min_pixels, max_n_token = 14, 3, 295936, 1024
    w, h = image.size
    if 0 < w * h < min_pixels:
        ratio = (min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_w = math.ceil(w / p) * p
    best_h = math.ceil(h / p) * p
    n_llm_h = math.ceil((best_h // p) / r)
    n_llm_w = math.ceil((best_w // p) / r)
    if n_llm_h * (n_llm_w + 1) + 2 > max_n_token:
        aspect = h / w
        max_w_f = math.sqrt((max_n_token - 2) / aspect + 0.25) - 0.5
        max_h_f = max_w_f * aspect
        cell = p * r
        if max_w_f < 1.0:
            best_h, best_w = (max_n_token - 2) // 2 * cell, cell
        elif max_h_f < 1.0:
            best_h, best_w = cell, (max_n_token - 3) * cell
        else:
            beta = min(
                math.floor(max_w_f) * cell / w,
                math.floor(max_h_f) * cell / h,
            )
            best_h = math.floor(h * beta / p) * p
            best_w = math.floor(w * beta / p) * p
        n_llm_h = math.ceil((best_h // p) / r)
        n_llm_w = math.ceil((best_w // p) / r)
    rgb = image.convert("RGB")
    padded = ImageOps.pad(rgb, (best_w, best_h), color=(127, 127, 127))
    span_tokens = n_llm_h * (n_llm_w + 1) + 2
    return padded, best_h // p, best_w // p, span_tokens


class DeepSeek41ImagePreparationTests(unittest.TestCase):
    def check_against_reference(self, img):
        prepared = images.prepare_deepseek41(encoded(img), images.MAX_PIXELS)
        expected_img, grid_h, grid_w, span_tokens = reference_prepare(img)
        self.assertEqual(prepared.patch, 14)
        self.assertEqual((prepared.grid_height, prepared.grid_width), (grid_h, grid_w))
        self.assertEqual(prepared.tokens, span_tokens)
        self.assertEqual((prepared.content_height, prepared.content_width), (0, 0))
        self.assertEqual(len(prepared.pixels), grid_h * 14 * grid_w * 14 * 3)
        self.assertEqual(prepared.pixels, expected_img.tobytes())
        return prepared

    def test_upscales_small_images_and_keeps_non_multiple_of_3_patch_grids(self):
        for w, h in ((64, 64), (320, 240), (600, 600), (800, 500), (1400, 900)):
            with self.subTest(size=(w, h)):
                self.check_against_reference(pattern(w, h, seed=w))

    def test_shrinks_large_and_extreme_aspect_images_within_1024_tokens(self):
        for w, h in ((4096, 3072), (3000, 120), (120, 3000)):
            with self.subTest(size=(w, h)):
                prepared = self.check_against_reference(pattern(w, h, seed=w))
                self.assertLessEqual(prepared.tokens, 1024)
                self.assertLessEqual(
                    prepared.grid_height * prepared.grid_width,
                    images.MAX_IMAGE_PATCHES
                    if hasattr(images, "MAX_IMAGE_PATCHES")
                    else 16384,
                )

    def test_transparent_images_composite_onto_neutral_pad_grey(self):
        rgba = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
        prepared = images.prepare_deepseek41(encoded(rgba), images.MAX_PIXELS)
        arr = np.frombuffer(prepared.pixels, np.uint8).reshape(
            prepared.grid_height * 14, prepared.grid_width * 14, 3
        )
        self.assertTrue((arr == 127).all())

    def test_respects_tighter_max_pixels_budget(self):
        prepared = images.prepare_deepseek41(
            encoded(pattern(1200, 1200, seed=9)), 120_000
        )
        self.assertLessEqual(
            prepared.grid_height * 14 * prepared.grid_width * 14, 120_000
        )

    def test_a_jpeg_past_the_source_limit_decodes_reduced_to_its_own_grid(self):
        # 1.8.2 decodes a JPEG past MAX_SOURCE_PIXELS reduced (_open's draft),
        # no smaller than its grid in either orientation: 4200x3600 stored,
        # turned a quarter by its tag, decodes at half its sides, and its
        # grid is its upright sides' (3600 wide, 4200 high).
        tag = Image.Exif()
        tag[0x0112] = 6
        stored = encoded(pattern(4200, 3600, seed=3), "JPEG")
        buffer = io.BytesIO()
        Image.open(io.BytesIO(stored)).save(buffer, "JPEG", exif=tag.tobytes())
        self.enterContext(mock.patch.object(images, "MAX_SOURCE_PIXELS", 2100 * 1800))
        decoded = []
        draft = JpegImagePlugin.JpegImageFile.draft

        def drafted(image, *args):
            result = draft(image, *args)
            decoded.append(image.size)
            return result

        with mock.patch.object(JpegImagePlugin.JpegImageFile, "draft", drafted):
            prepared = images.prepare_deepseek41(buffer.getvalue(), images.MAX_PIXELS)
        self.assertEqual(decoded, [(2100, 1800)])
        n_llm_h, n_llm_w, best_h, best_w = images.deepseek41_grid(
            4200, 3600, images.MAX_PIXELS
        )
        self.assertEqual(
            (prepared.grid_height, prepared.grid_width, prepared.tokens),
            (best_h // 14, best_w // 14, n_llm_h * (n_llm_w + 1) + 2),
        )
        self.assertEqual(len(prepared.pixels), best_h * best_w * 3)


def data_url(img):
    return "data:image/png;base64," + base64.b64encode(encoded(img)).decode()


class DeepSeek41ImageRequestTests(fixtures.HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = deepseek_tokenizer()
        ids = cls.tokenizer.convert_tokens_to_ids
        cls.image_token = ids(DEEPSEEK_IMAGE)
        cls.stop = ids("<｜end▁of▁sentence｜>")

    def harness(self, *plans):
        return super().harness(
            fixtures.FakeRuntime(*plans),
            tokenizer=self.tokenizer,
            chat_format=deepseek_format(self.tokenizer),
            image_format=images.DEEPSEEK41_IMAGES,
            max_context=4096,
            vision=True,
        )

    def test_chat_image_widens_to_deepseek41_span_tokens(self):
        img = pattern(600, 500, seed=5)
        prepared = images.prepare_deepseek41(encoded(img), images.MAX_PIXELS)
        harness = self.harness(fixtures.Plan([[self.stop]]))
        message = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url(img)}},
                {"type": "text", "text": "Describe."},
            ],
        }
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", fixtures.chat_body(messages=[message])
        )
        self.assertEqual(status, 200, payload)
        request = harness.backend.runtime.requests[0]
        frame = request.frame
        self.assertEqual(len(frame.image_spans), 1)
        span = frame.image_spans[0]
        self.assertEqual(span.tokens, prepared.tokens)
        self.assertEqual(
            (span.grid_height, span.grid_width, span.patch),
            (prepared.grid_height, prepared.grid_width, 14),
        )
        self.assertEqual(
            list(frame.prompt_tokens[span.offset : span.offset + span.tokens]),
            [self.image_token] * prepared.tokens,
        )
        # The engine asks for the pixels apart from the request
        # (PixelsRequestEvent), which the request's provider gives, as many
        # bytes as the span's grid holds.
        self.assertEqual(request.pixel_provider(0), prepared.pixels)
        self.assertEqual(len(prepared.pixels), span.pixel_bytes)
        # The span carries DeepSeek-V4.1's rule, and a request of the frame's
        # prompt and span passes the wire's own check of it, as the engine's
        # protocol does.
        self.assertEqual(span.span_rule, "deepseek41")
        wire.serialize_message(
            native_peer.request_frame(
                prompt_tokens=frame.prompt_tokens,
                image_spans=frame.image_spans,
            )
        )
