| model                          |       size |     params | backend    | ngl | threads | n_batch |  fa | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | ------: | --: | ------------ | --------------: | -------------------: |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |   1 | Vulkan1      |          pp2048 |    13630.30 ± 117.43 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | Vulkan     |  99 |       3 |     512 |   1 | Vulkan1      |           tg256 |       455.34 ± 22.58 |

build: 106a9139a (2501)
