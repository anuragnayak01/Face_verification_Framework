# Environment (2026-12-08T11:44:36)

- Python 3.12.15; Linux-7.0.0-44-generic-x86_64-with-glibc2.39
- CPU: x86_64
- GPUs: ['GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-ac79720e-465d-604f-77ef-23ce29d4a076)', '  MIG 1g.24gb     Device  0: (UUID: MIG-e3b4caab-3d5e-59da-b511-912407a65cb8)', '  MIG 1g.24gb     Device  1: (UUID: MIG-9416173c-0e50-50e6-b4f8-d9117e6e876b)', '  MIG 1g.24gb     Device  2: (UUID: MIG-c1433584-b64a-5f40-8301-dbeb8ed10f49)', '  MIG 1g.24gb     Device  3: (UUID: MIG-98e8b333-2654-5869-a965-9a2ebdbd81c2)', 'GPU 1: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-092fcb79-22f5-1638-6f60-de9dada41152)', '  MIG 1g.24gb     Device  0: (UUID: MIG-466bc5d7-aa83-55df-bbb8-dd742d942917)', '  MIG 1g.24gb     Device  1: (UUID: MIG-4a169099-aa46-5402-8fdc-dbea2bb9985e)', '  MIG 1g.24gb     Device  2: (UUID: MIG-d73b24fe-658d-50ed-9477-c128e5de365f)', '  MIG 1g.24gb     Device  3: (UUID: MIG-1d26a730-a3a2-5a76-aa3b-550c416cd3a4)']; driver ['580.196.07']
- Packages: numpy 2.4.6, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pillow 12.3.0, torch 2.13.0, torchvision 0.28.0, insightface 2.1, onnxruntime-gpu 1.31.1, opencv-python 5.0.0.93, opencv-python-headless 5.0.0.93, pyarrow 25.0.1, pyyaml 6.0.3, kagglehub 1.0.3
- Seed 42; split fractions {'view_train': 0.35, 'fusion_fit': 0.25, 'calib': 0.15, 'test': 0.25}; age settings {'min_gap': 3, 'small_max': 5, 'medium_max': 15, 'sam_multistep_over': 1000, 'sam_step': 5}; pair settings {'max_pairs_per_person_per_category': 10, 'impostor_ratio': 1.0, 'hard_impostor_topk': 20}

## Checkpoints (SHA-256)


## Pair sets

                  set  rows  genuine  impostor  unique_image_pairs  persons
                fgnet  9906     4953      4953                9845       82
           fgnet_hard  9896     4953      4943                8152       82
          morph_calib  1332      666       666                1332      683
     morph_calib_hard  1332      666       666                1119      239
     morph_fusion_fit  2492     1246      1246                2492     1283
morph_fusion_fit_hard  2492     1246      1246                2116      428
           morph_test  2514     1257      1257                2514     1272
      morph_test_hard  2514     1257      1257                2149      414
