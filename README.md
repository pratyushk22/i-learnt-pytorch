# PyTorch Learning Journey

My hands-on notes, exercises, and implementations from [Daniel Bourke's PyTorch for Deep Learning course](https://www.learnpytorch.io/).

This repository follows the course from core tensor operations through computer vision, transfer learning, Vision Transformers, experiment tracking, and deploying a model as a small web app.

## What I covered

| Notebook | Topics |
| --- | --- |
| `walk-along.ipynb` | PyTorch fundamentals, tensors, device management, linear-regression workflow, binary and multiclass classification, neural-network building blocks, training/testing loops, MNIST computer vision, and model saving/loading. |
| `walk-along-2.ipynb` | Modularising notebooks into Python scripts, a TinyVGG-style image classifier, transfer learning with EfficientNet-B0, prediction analysis, TensorBoard, and experiment tracking. |
| `walk-along-3.ipynb` | Replicating the core components of a Vision Transformer (ViT), fine-tuning EfficientNet-B2 for food classification, measuring inference time, and deploying a Gradio app to Hugging Face Spaces. |

## Key concepts explored

- Creating, indexing, reshaping, and manipulating PyTorch tensors
- Moving computation between CPU, CUDA, and Apple Silicon (MPS)
- Building custom `nn.Module` models and defining `forward()` passes
- Training loops: forward pass, loss calculation, gradient reset, backpropagation, and optimizer updates
- Binary and multiclass classification with `BCEWithLogitsLoss` and `CrossEntropyLoss`
- Evaluation using accuracy, precision, recall, F1 score, and confusion matrices
- Loading and batching image data with `Dataset`, `DataLoader`, and `torchvision`
- Transfer learning with pretrained EfficientNet models
- Writing reusable training utilities and tracking runs with TensorBoard
- Implementing ViT components: patch embeddings, multi-head self-attention, MLP blocks, residual connections, and transformer encoders
- Serving an image classifier with Gradio and Hugging Face Spaces

## Project structure

```text
.
├── walk-along.ipynb          # Fundamentals through computer vision
├── walk-along-2.ipynb        # Modularisation, transfer learning, tracking
├── walk-along-3.ipynb        # ViT replication and deployment
├── going_modular/            # Reusable data, training, model, and utility code
├── foodvision/               # Gradio food-classification demo
├── data/                     # Pizza, steak, and sushi datasets / sample images
├── models/                   # Saved PyTorch weights
└── helper_functions.py       # Course helper functions
```

## FoodVision demo

The `foodvision/` folder contains a compact image-classification demo. It uses a pretrained EfficientNet-B2 feature extractor to classify an uploaded image as one of:

- Pizza
- Steak
- Sushi

To run it locally:

```bash
cd foodvision
pip install -r requirements.txt
python app.py
```

## Running the notebooks

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies used in the notebooks:

   ```bash
   pip install torch torchvision matplotlib scikit-learn torchmetrics pandas tqdm tensorboard gradio torchinfo mlxtend
   ```

4. Start Jupyter and open a notebook:

   ```bash
   jupyter notebook
   ```

Some notebooks download the pizza/steak/sushi dataset and course helper code when needed. Hardware acceleration is selected where available; the notebooks include support for CUDA and Apple Silicon's MPS backend.

## Acknowledgements

Built while following Daniel Bourke's [PyTorch for Deep Learning](https://www.learnpytorch.io/) course and its accompanying [course repository](https://github.com/mrdbourke/pytorch-deep-learning).

## License

This repository is for learning and experimentation. Please refer to the original course and dataset sources for their respective licenses.
