# Fashion-MNIST four-class subset

The source uses the 28 × 28 grayscale Fashion-MNIST train and test partitions. The downloader uses Torchvision's resource checksums and the original Fashion-MNIST repository as its HTTPS source. Fashion-MNIST is distributed under the MIT license. [Original dataset and license](https://github.com/zalandoresearch/fashion-mnist)

| Class index | Original label | Name | Train | Validation | Test |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 0 | T-shirt/top | 4,000 | 500 | 1,000 |
| 1 | 1 | Trouser | 4,000 | 500 | 1,000 |
| 2 | 8 | Bag | 4,000 | 500 | 1,000 |
| 3 | 9 | Ankle boot | 4,000 | 500 | 1,000 |

Seed 42 shuffles each selected class within the original training partition. Four thousand items become train, and the next 500 become validation. The test split includes every image of the four labels in the original test partition. The [manifest](manifest.csv) records original partition and index, label and class. Pixel values are scaled linearly to [−1, 1] for the U-Net. Test images provide the reference distributions and the feature classifier check.

```powershell
python -m data.download
```
