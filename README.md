# CT FM Auditing

Code for auditing methods for CT Foundation Models (CT FM).

The repository implements two branches for CT FM similarity analysis:

- **General Representation Analysis** using k-nearest neighbors and global geometric similarity using CKA (Centered Kernel Alignment).
- **Encoded Information Analysis** to inspect the learned feature space, using UMAP visualizations and Spatial Autocorrelation.

## Repository Structure

### `src/`

- `extractors/` contains the feature extractors for the supported Foundation Models. Each extractor can be run to extract features from a dataset.
- `utils/` contains shared utility functions used by the analysis scripts.
- `dinov2/` contains DINOv2 code utilized from VoxelFM.

### `scripts/`

Analysis code for visualizations:

- `run_extraction` — extracts features from the Foundation Models in the registry.
- `bias_discovery` — initial analysis of which biases exist in the metadata.
- `nn_similarity` — nearest-neighbor similarity across embeddings.
- `cka_similarity` — global geometric similarity using CKA.
- `visualize_umap` — visual analysis using UMAP.
- `sa_join_counts` — join-counts analysis of the embeddings and metadata.
- `sa_morans` — Moran's I analysis of the embeddings and metadata.

## Feature Extraction

To extract embeddings for a dataset, run the extractor for the desired Foundation Model.

Each row maps one patient to one NIfTI file. The extractor loads the images, runs the Foundation Model, and stores the extracted features as a PyTorch tensor.
