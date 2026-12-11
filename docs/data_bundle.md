# Ultrafast-Bench data bundle: DeepSeek-V4.1-Flash, 4 GPUs, TP4

Data the Ultrafast-Bench task mounts read-only. The model checkpoint itself is not included; download it from the official DeepSeek-V4.1-Flash repository.

| Path | What | Mounted as |
|---|---|---|
| `reference_data/` | prompts (1,242 to 131,072 tokens), reference outputs, prefill dumps used by the starter and the checks the agent can run | `/data/reference_data` (`USB_HOST_REF`) |
| `weights_cache/<hash>/rankN.pt.part-*` | **not in this version.** The processed TP4 weight cache (four ranks of 137 GB, as 20 GiB parts) is optional: the engine builds it from the checkpoint on first start. `MANIFEST.json` lists its checksums | `/data/weights_cache` (`USB_HOST_WCACHE`) |
| `flashinfer_cubins/*.tar` | FlashInfer kernel store (0.6.18 artifacts), one tar per artifact set | `/data/flashinfer_cubins` (`USB_HOST_CUBINS`) |

After download, run `bash restore.sh` (included in the downloaded dataset directory) once: it unpacks the kernel store and, when the weight parts are present, reassembles and checks the rank files against `MANIFEST.json`.

The weight cache is derived from the DeepSeek-V4.1-Flash checkpoint and inherits its license terms.
