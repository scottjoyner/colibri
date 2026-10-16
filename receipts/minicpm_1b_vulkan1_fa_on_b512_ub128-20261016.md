| model                          |       size |     params | backend    | ngl | threads | n_batch | n_ubatch |  fa | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | -------: | --: | ------------ | --------------: | -------------------: |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |      128 |   1 | Vulkan1      |          pp2048 |   14041.49 ± 1497.90 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |      128 |   1 | Vulkan1      |           tg256 |        469.76 ± 0.07 |

build: 106a9139a (2501)
