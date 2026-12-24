# Moroccan carved wooden doors

The dataset contains 31 author-attributed Wikimedia Commons photographs of Moroccan wooden doors and their architectural surrounds. The image selection includes carved, painted and decorated work, from close studies of the wood to doors framed by stone arches or tile. The manifest records a human-written caption, source page, author, license, download URL, source checksum, prepared checksum and framing controls for each image. [Image manifest](manifest.csv)

| Split | Pictures | Site or source groups |
| --- | ---: | ---: |
| Train | 24 | 19 |
| Held out | 7 | 3 |

Group IDs are exclusive to one split. All 31 prepared files were checked against their listed SHA-256 and decoded as 512 × 512 images. The decoded contact sheet was reviewed for motif, framing, near-duplicates, watermarks and unrelated subjects. The held-out split assesses resemblance to real photos after training. It contains three groups, so it provides only a small comparison set.

The preparation script applies EXIF orientation, an optional recorded crop, and a square crop controlled by the manifest. It then resizes to 512 × 512 and writes JPEGs. Cached source files and generated crops are local. Run `python -m data.download` from TP5 to reproduce the prepared data.

Individual images are listed as CC BY, CC BY-SA, CC0 or public domain. Use the source and license URLs in each row when reusing the image and carry through any applicable ShareAlike terms for crops. The benchmark's nearest-neighbor panel includes source credits. [Wikimedia Commons reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)
