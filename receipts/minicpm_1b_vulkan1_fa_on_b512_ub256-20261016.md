| model                          |       size |     params | backend    | ngl | threads | n_batch | n_ubatch |  fa | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | -------: | --: | ------------ | --------------: | -------------------: |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |      256 |   1 | Vulkan1      |          pp2048 |    12279.49 ± 755.68 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |      256 |   1 | Vulkan1      |           tg256 |       459.87 ± 14.77 |

build: 106a9139a (2501)
