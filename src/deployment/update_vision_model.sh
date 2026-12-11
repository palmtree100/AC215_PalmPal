Changing the selection file alone will **not** switch the model in the current GKE setup. The selection file is at the repository root, `selected_model/selected_model_name.txt` (not under `models/`). The build and serving code currently hard-codes the ConvNeXt checkpoint in `scripts/prepare-model.sh`, `deploy_images/__main__.py`, `src/api-service/Dockerfile.cloud_run`, and `src/api-service/vision_adapter.py`. The validation script will reject another path, and the image may not package it.

To support another checkpoint, those parts need to be made consistent: validate and include the selected checkpoint in the API image, and point the serving adapter at it. The adapter also expects a PyTorch/timm checkpoint with `timm_name`, `num_classes`, `classes`, `state_dict`, `input_size`, `mean`, and `std`; a different model format or architecture may require adapter changes.

Once that support is in place, the GKE rollout is the same pattern as the Chroma update: run `pulumi up --stack dev -y` in `/app/deploy_images`, then `./scripts/deploy-k8s.sh` from `/app`. That updates the digest-pinned API image and rolls out the `api-service` deployment. Verify with `kubectl -n palmpal-app rollout status deployment/api-service`.

----
vertex_ft_efficientnet_b0_uf16_n400_v2