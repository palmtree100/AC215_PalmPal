For an existing GKE deployment, update the local snapshot, then rebuild and redeploy the Chroma image. The `deploy_images` stack hashes `src/rag-service/docker-volumes/chromadb`, so a changed snapshot produces a new image. `deploy-k8s.sh` applies that image to the StatefulSet; its init container detects the new snapshot version and copies it onto the persistent volume before Chroma starts.

From the repo root, start the deployment shell:

```bash
cd src/deployment
./docker-shell.sh
```

Inside the container, run:

```bash
cd /app/deploy_images
pulumi stack select dev
pulumi up --stack dev -y

cd /app
./scripts/deploy-k8s.sh
```

Use the same Pulumi stack you use for the deployed cluster if it isn’t `dev`. The deploy script waits for the `vector-db` StatefulSet rollout. You can check it afterward with:

```bash
kubectl config current-context
kubectl -n palmpal-app rollout status statefulset/vector-db
kubectl -n palmpal-app logs vector-db-0 -c restore-palm-snapshot
```

**Important:** when the snapshot version changes, the init container clears the existing Chroma data on the persistent volume before copying in the new snapshot. Back up anything you need from the current GKE database first.