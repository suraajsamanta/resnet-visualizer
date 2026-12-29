# Inside ResNet-18

**[Open the interactive demo](https://suraaj.me/resnet)** · [Run locally](#run-locally) · [How it works](#how-it-works)

What happens between a photo of a cat and the prediction “Egyptian cat”? Follow your own image through a pretrained ResNet-18, inspect individual feature maps, and switch off the residual connections to see how the prediction changes.

[![ResNet-18 explorer showing Chelsea the cat, the five highest-scoring classes and 24 colorful feature maps from the first convolution](docs/explorer.png)](https://suraaj.me/resnet)

The entire model runs in your browser with **ONNX Runtime Web and WebAssembly**. Once the model loads, you can try another photo without sending the image to a server.

## Try it with Chelsea

**1. Look at the whiskers.** Start at **Stem** and open channel **#19** in the first row. You can still trace the edges of Chelsea’s eyes and whiskers. Each tile uses its own color scale. Open a tile to compare its mean and maximum activation with another channel’s.

**2. Jump to block 4.2 and turn on Grad-CAM.** The original 64 maps at 112 × 112 have become 512 maps at 7 × 7. The overlay on the left highlights regions that support the top prediction. Its coarse resolution is a consequence of that final grid.

![Grad-CAM overlay on Chelsea alongside the 7 by 7 feature maps from the last residual block](docs/grad-cam.png)

**3. Turn off Grad-CAM, then uncheck Skip connections.** The photo and learned weights stay the same. On this example, all three cat classes disappear from the top five. The model still assigns its new top choice a score of 42.5%, a useful reminder that a high score can accompany a wrong answer.

![Same cat with all eight shortcuts disabled, showing different feature maps and five unrelated predictions](docs/shortcuts-off.png)

The network was trained with shortcuts. Removing them at inference time shows how this particular model depends on them. Comparing architectures would require training a second model.

## How it works

- **Input.** The browser takes a 224 × 224 center crop and normalizes RGB values with ImageNet statistics.
- **Intermediate outputs.** A custom PyTorch export exposes the stem, all eight residual blocks, the class scores and a heatmap in one ONNX graph. Changing layers or sorting channels reuses the previous forward pass.
- **Shortcut experiment.** Each block computes `ReLU(F(x) + s · shortcut(x))`. A scalar input sets `s` to 1 or 0 across all eight blocks, including the projection shortcuts that change dimensions.
- **Grad-CAM.** ResNet-18 averages each final feature map before a linear classifier. For a class score, the gradient at each spatial location is the classifier weight divided by 49. The export can therefore compute the same normalized heatmap directly from the weights, without a browser-side backward pass.

## Run locally

From the repository root, run the following command and visit [localhost:8000](http://localhost:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory public
```

The static files include the model, labels and ONNX Runtime Web. No build, API key or GPU is needed. The first load transfers about 60 MB. Inference runs in the browser and selected images stay on the device.

To deploy, serve the contents of `public/` over HTTP or HTTPS with WebAssembly MIME support. Relative paths allow hosting under a subdirectory. The live demo is deployed separately from this repository.

## Optional model export

Run `python3 scripts/export-resnet.py` from the repository root with Python 3.11, torch 2.3.1, torchvision 0.18.1 and onnx 1.16.2. This downloads the pretrained weights if needed and overwrites the bundled model and labels.

## Credits

- [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), ImageNet-1K V1 weights. [TorchVision license](public/vision-license.txt)
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.22.0. [Runtime license](public/ort-license.txt)
- Chelsea the cat by Stefan van der Walt, via scikit-image (CC0).

## Browser test

With the local server running, use Node.js 22 or newer in a second terminal.

```sh
npm ci
npx playwright install chromium
npm test
```

The test checks all nine output shapes, toggles the heatmap and shortcuts, opens a channel, and uploads a generated image. It fails if the page makes an HTTP request during those interactions.
