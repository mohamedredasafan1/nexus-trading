---
name: Order Flow Imbalance
description: Book quoted-volume imbalance as short-horizon pressure signal.
---

# Order Flow Imbalance

Feed L2 into `BookImbalanceSignal.from_depth` per instrument. Use as entry timing filter before ALO posts.
