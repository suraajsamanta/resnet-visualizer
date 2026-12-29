# Inside ResNet-18

[Live demo](https://suraaj.me/resnet)

Explore how a pretrained ResNet-18 processes a photo. Drop an image onto the page to inspect the first convolution and all eight residual blocks, rank channels by mean activation, and view a Grad-CAM overlay for the top ImageNet class. Toggle skip connections to see how the predictions change.

## Run locally

From the repository root, run the following command and visit [localhost:8000](http://localhost:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory public
```

The static files include the model, labels and ONNX Runtime Web. No build, API key or GPU is needed. The first load transfers about 60 MB. Inference runs in the browser and selected images stay on the device.

To deploy, serve the contents of `public/` over HTTP or HTTPS with WebAssembly MIME support. Relative paths allow hosting under a subdirectory. The live demo is deployed separately from this repository.

## Interpreting results

- The model sees a 224 × 224 center crop, normalized with ImageNet statistics.
- Each feature map has its own color scale. Use the enlarged view for numerical values.
- Grad-CAM uses the top class's classifier weights and the final 7 × 7 feature maps. Global average pooling makes this equivalent to gradient weighting up to a constant.
- Disabling shortcuts removes all eight residual additions without retraining. Treat the resulting scores as an experiment.

## Optional model export

Run `python3 scripts/export-resnet.py` from the repository root with Python 3.11, torch 2.3.1, torchvision 0.18.1 and onnx 1.16.2. This downloads the pretrained weights if needed and overwrites the bundled model and labels.

## Credits

- [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), ImageNet-1K V1 weights. [TorchVision license](public/vision-license.txt)
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.22.0. [Runtime license](public/ort-license.txt)
- Chelsea the cat by Stefan van der Walt, via scikit-image (CC0).
