# API image input

Chat Completions (`/v1/chat/completions` and `/beta/chat/completions`) takes
images as content parts of `user` and `tool` messages and loads them itself, before the
model's processor sees them (`atom/entrypoints/openai/images.py`). What a
client may send follows DeepSeek's
[vision contract](https://api-docs.deepseek.com/guides/vision/), which agrees
with OpenAI's where the two overlap. An image part below that breaks these
rules is HTTP 400 before generation.

| Part | Source |
|---|---|
| `{"type": "image_url", "image_url": {"url": ..., "detail": ...}}` | a base64 data URL, or an http(s) URL |
| `{"type": "file", "file": {"file_data": ...}}`, or `file_data` on the part | a base64 data URL |
| `{"type": "image", "image": ...}`, as some processors spell it | as for `image_url` |

- **Sources.** A base64 data URL, or a public http(s) URL of at most 8192
  characters, downloaded within 60 s; never a server path or `file://`. There
  is no Files API, so a `file_id` is refused.
- **Formats.** JPEG, PNG, GIF (its first frame) and WebP, recognised from the
  bytes rather than the type a data URL declares or a server sends. The image
  keeps its own mode, unless it is scaled (below); color conversion comes
  after loading (Transparency, below).
- **Size.** An image is at most 32 MiB, base64 or fetched, and a request's
  images at most 64 MiB together, and a request carries at most 600 images.
  An image with a side longer than 8192 px, or 4096 px from 15 images a
  request on, is scaled down to fit, keeping its aspect ratio, where
  DeepSeek's contract refuses it; it still holds at most that side squared
  in pixels (67.1 or 16.8 megapixels).
  Beyond DeepSeek's limits, a request's images hold at most 256 megapixels
  together once decoded, as their headers say before any is decoded: images
  that compress well would otherwise fit the byte limits and decode to tens
  of GiB.
- **`detail`.** `low` downscales the image to fit 512x512; `high`, `original`
  and `auto` keep it as it is, within the side limit above.
- **Transparency.** Every model but Kimi-K3 (DeepSeek-V4.1, Qwen,
  MiniMax-M3) sees a transparent image over white where the color under its
  fully transparent pixels is gone (it has some, all zero, as most tools
  save them); otherwise it sees the image with its alpha dropped, scaled or
  not, as its reference processor shows it. These models ignore an RGB or
  16-bit color key, as their references do; Kimi-K3 applies a 16-bit gray
  one (turned to alpha before scaling), not an RGB one. Kimi-K3 composites
  transparency over its own chessboard, and its scaled images keep their
  alpha as Pillow scales it, premultiplied; for the others a transparent
  image is read as above before it is scaled.
- **Roles.** Images belong to `user` messages and, beyond DeepSeek's
  contract, to `tool` results (a tool may return a screenshot or a figure, as
  on Responses and Messages); in any other message they are refused. The chat
  template places a tool result's images: one with no slot for them answers
  400, its image count not matching its placeholders. Where the template sorts
  a turn's tool results into the order of its calls (Kimi-K3, DeepSeek-V4.1),
  the tool results are put in the order the template renders them, read from
  a render of the request, so each image meets its own message (the images
  are bound in message order); images the template would still place in
  another order are refused with 400.

Whether a deployment serves images at all is the model's to say:
DeepSeek-V4.1 refuses them under DSpark and DP attention.

## Responses and Messages

`/v1/responses` and `/v1/messages` take images in the places below,
translate them to the parts above, and check and load them the same way.

| Endpoint | Image | Where |
|---|---|---|
| `/v1/responses` | `{"type": "input_image", "image_url": ..., "detail": ...}` | `user` and `developer` messages, and the `output` of `function_call_output` and `custom_tool_call_output` |
| `/v1/messages` | `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` or `{"source": {"type": "url", "url": ...}}` | `user` messages, and the `content` of `tool_result` |

A `file_id` and a `file` source are refused, as there is no Files API, and so
is an image anywhere else (`system`, `assistant`), or with `kv_transfer_params`:
only Chat Completions hands an image request from prefill to decode (below).
A request without images renders as before.

## Prefill/decode handoff

Over P/D, Chat Completions serves an image request with the image loaded on
the prefill instance (P) only:

1. P's request carries `return_token_ids: true` and `kv_transfer_params` with
   `do_remote_decode: true`. Its response's `kv_transfer_params` hold the
   prompt with the image placeholders expanded (`prompt_token_ids_b64`, the
   base64 of its ids as little-endian uint32), the image's `cache_seed` and the
   prompt's `mrope_position_delta`.
2. The decode instance (D) takes the same messages with P's
   `kv_transfer_params`, `do_remote_prefill: true`, `cache_seed`,
   `mrope_position_delta` and the ids among them (also read as a JSON list,
   `prompt_token_ids`). It runs on those ids and does not load the image:
   `cache_seed` keys its prefix cache as P's did, and the delta places its
   decode positions where P's prompt ended.

Without the ids or `cache_seed`, D loads and processes the image
itself. `cache_seed` must be an integer in `[0, 2**64)` and
`mrope_position_delta` an integer no larger in magnitude than the model's
context length, on every endpoint, or the request is HTTP 400; D reads them
only together with `do_remote_prefill` and `cache_seed`, and then also refuses
a delta outside `[1 - n, 0]` for a prompt of `n` ids. Such a D request
cannot fall back to a local prefill, as it has no image to prefill: when it
would (D has no KV connector, its receive failed, or the KV it received is
gone after a preemption or a KV change), it finishes with an `unschedulable`
reason. A RapidServe server, which prefills every request itself, refuses it
with HTTP 400, and so does DeepSeek-V4.1 running DSpark, as for any image
request.

## Public URLs

A URL is fetched only from a host that resolves to global addresses, and so
is every redirect. The download connects to the address that was checked, so
DNS cannot answer differently the second time. Loopback, private, link-local
and other internal addresses are refused, and no HTTP proxy is used: a proxy
would connect on the client's behalf. Redirects stay on http(s).

Set `ATOM_IMAGE_URL_ALLOW_PRIVATE=1` where clients are trusted with the
internal network, for an intranet image store or egress only through a
proxy. Downloads then go to any address, through the system proxy if one is
set.

These rules are the server's. The offline engine (`LLM.generate`) still reads
what it is given, server paths included.
