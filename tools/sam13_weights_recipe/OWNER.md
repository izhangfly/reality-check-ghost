# Publish the Kestrel + SAM 3 candidate weights

The local staged weight tree can be uploaded directly by an authorized team maintainer. This recipe archive contains the manifest, the documents and the scripts. Keep the weight downloads and staged tree on the external data volume.

## Recreate the staged tree

Use an authenticated Hugging Face account with repository write access and authorized access to the official SAM 3 snapshot. If you already have the staged image-only SAM asset directory, use it directly as `--sam` and skip the official SAM download and export.

```bash
hf download tng4480/kestrel-loop --revision 3e3a6a16897a97358aead6435c6479c4eb0330db --local-dir "$K_BASE"
hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir "$SAM_SOURCE" \
  'LICENSE' 'config.json' 'merges.txt' 'model.safetensors' 'processor_config.json' \
  'special_tokens_map.json' 'tokenizer.json' 'tokenizer_config.json' 'vocab.json'
python sam3_pack_export.py "$SAM_SOURCE" "$SAM_EXPORT"
python stage.py --base "$K_BASE" --sam "$SAM_EXPORT" "$CANDIDATE"
python stage.py --verify-only "$CANDIDATE"
```

The export script requires NumPy and validates the official checkpoint and processor file identities. The stage script verifies all file bytes against the manifest. Kestrel's original model card is preserved under `upstream/`.

## Publish a new public model repository

Set `MODEL_REPO` to a new model repository under the authenticated maintainer's namespace. The create and upload commands are intended for that separate evaluation candidate.

```bash
hf auth whoami
hf repos create "$MODEL_REPO" --repo-type model --public
hf upload "$MODEL_REPO" "$CANDIDATE" . --repo-type model --commit-message 'Add pinned Kestrel and SAM 3 candidate weights'
```

Record the immutable upload revision as `MODEL_SHA`. The following checks confirm public access, absence of gating and exact source and distribution identities without downloading the large weights a second time.

```bash
python verify_remote.py "$MODEL_REPO" "$MODEL_SHA" "$CANDIDATE"
```
