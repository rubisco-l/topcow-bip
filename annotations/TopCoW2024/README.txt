###############################################
TopCoW 2024 MICCAI Challenge Data Release

Website: https://topcow24.grand-challenge.org/
 _________________________
< Welcome to TopCoW 2024! >
 -------------------------
        \   ^__^
         \  (oo)\_______
            (__)\       )\/\
                ||----w |
                ||     ||
###############################################


1. Overview

This public dataset is released for the
TopCoW (Topology-Aware Anatomical Segmentation of the Circle of Willis for CTA and MRA) challenge,
to be held with the Medical Image Computing and Computer Assisted Intervention (MICCAI) conference in October 2024.


2. Data Usage License

Following the definitions of "https://opendata.swiss/en/terms-of-use" on open data use,
the following license is chosen:
    "Terms of data use:

    Open use. Must provide the source. Use for commercial purposes requires permission of the data owner.
      * You may use this dataset for non-commercial purposes.
      * You may use this dataset for commercial purposes, but you must seek prior permission from the data owner.
      * You must provide the source (author, title and link to the dataset)."

By downloading the data, you agree with the license terms.

For more information, please refer to the "License.txt" file in the same release folder.


3. Contents of Data

The training data consist of
- 250 (=125 pairs) CTA and MRA for TopCoW 2024 challenge
- voxel annotations for CoW multi-class segmentation
- bounding box annotations for CoW object detection
- edge list annotations for CoW graph classification

The training (Tr) data folder has the following sub-folders:

* `imagesTr`: Angiographic scans in nifti format, 16-bit signed. LPS+ orientation
  * The nifti filenames are saved with schema: `topcow_{modality}_{pat_id}_0000.nii.gz`
    * `modality`: `mr` for MRA, `ct` for CTA
    * `pat_id`: patient ID, `001`, `002`, ...
* `cow_seg_labelsTr`: Multi-class segmentation mask nifti with CoW anatomical labels
  * Voxel values for different CoW vessel segments:
    * 0: Background, 1: BA, 2: R-PCA, 3: L-PCA, 4: R-ICA, 5: R-MCA, 6: L-ICA, 7: L-MCA, 8: R-Pcom, 9: L-Pcom, 10: Acom,11: R-ACA, 12: L-ACA, 15: 3rd-A2
* `roi_loc_labelsTr`: Size and location info for the CoW region of interest (ROI) i.e. the 3D bounding box:
  * Text file containing the size and location of the 3D bounding box info
    * Size = number of pixels along the x, y, z axis
    * Location = coordinate of the x-min, y-min, z-min (0-indexed)
* `antpos_edges_labelsTr`: Edge list of anterior and posterior edges of the CoW graph
  * Yml file indicating the presence of edges (0: absent, 1: present)
    * 4 edges for `anterior` part, roughly from left to right:
      * L-A1
      * Acom
      * 3rd-A2
      * R-A1
    * 4 edges for `posterior` part, roughly from left to right:
      * L-Pcom
      * L-P1
      * R-P1
      * R-Pcom

We also release 10 (=5 pairs) CTA and MRA from TopCoW challenge in folder `imagesVal` but without the accompanying annotations.
The small validation set is intended to validate the docker submission technically and not counted towards the ranking.


4. Citation

If you use TopCoW challenge data in your work, please cite our challenge pre-print:

@misc{topcowchallenge,
    title={Benchmarking the CoW with the TopCoW Challenge: Topology-Aware Anatomical Segmentation of the Circle of Willis for CTA and MRA},
    author={Kaiyuan Yang and Fabio Musio and Yihui Ma and Norman Juchler and Johannes C. Paetzold and Rami Al-Maskari and Luciano Höher and Hongwei Bran Li and Ibrahim Ethem Hamamci and Anjany Sekuboyina and Suprosanna Shit and Houjing Huang and Chinmay Prabhakar and Ezequiel de la Rosa and Diana Waldmannstetter and Florian Kofler and Fernando Navarro and Martin Menten and Ivan Ezhov and Daniel Rueckert and Iris Vos and Ynte Ruigrok and Birgitta Velthuis and Hugo Kuijf and Julien Hämmerli and Catherine Wurster and Philippe Bijlenga and Laura Westphal and Jeroen Bisschop and Elisa Colombo and Hakim Baazaoui and Andrew Makmur and James Hallinan and Bene Wiestler and Jan S. Kirschke and Roland Wiest and Emmanuel Montagnon and Laurent Letourneau-Guillon and Adrian Galdran and Francesco Galati and Daniele Falcetta and Maria A. Zuluaga and Chaolong Lin and Haoran Zhao and Zehan Zhang and Sinyoung Ra and Jongyun Hwang and Hyunjin Park and Junqiang Chen and Marek Wodzinski and Henning Müller and Pengcheng Shi and Wei Liu and Ting Ma and Cansu Yalçin and Rachika E. Hamadache and Joaquim Salvi and Xavier Llado and Uma Maria Lal-Trehan Estrada and Valeriia Abramova and Luca Giancardo and Arnau Oliver and Jialu Liu and Haibin Huang and Yue Cui and Zehang Lin and Yusheng Liu and Shunzhi Zhu and Tatsat R. Patel and Vincent M. Tutino and Maysam Orouskhani and Huayu Wang and Mahmud Mossa-Basha and Chengcheng Zhu and Maximilian R. Rokuss and Yannick Kirchhoff and Nico Disch and Julius Holzschuh and Fabian Isensee and Klaus Maier-Hein and Yuki Sato and Sven Hirsch and Susanne Wegener and Bjoern Menze},
    year={2024},
    eprint={2312.17670},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2312.17670},
}


5. Contact

Kaiyuan Yang (kaiyuan.yang@uzh.ch) and Prof. Bjoern Menze (bjoern.menze@uzh.ch) from University of Zurich


Updated July-17-2024
