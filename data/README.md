# Dataset attribution and access

[RescueNet](https://doi.org/10.6084/m9.figshare.c.6647354.v1) by Rahnemoonfar, Chowdhury and Murphy supplies Hurricane Michael images and semantic labels. Use PowerShell from the repository root to run ./data/download_rescuenet.ps1. Check the source terms and class guide on Figshare before reuse.

[CRASAR-U-DROIDs](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs) by Manzini et al. supplies the Hurricane Idalia orthomosaics and damage polygons under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected two UAS scenes, cropped footprints, grouped labels and calculated scores. Run python data/download_idalia.py with curl.exe available. The commit and filenames are pinned in idalia_manifest.json.

The repository contains derived records with source identifiers and coarse spatial groups. These can be linked to public source records. No raw images, camera coordinates, trained weights or manuscripts are distributed. MIT covers original software only. Dataset terms and attribution obligations apply independently.
