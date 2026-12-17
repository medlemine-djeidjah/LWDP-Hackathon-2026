# Slide 5 — Methodology and model architecture

Estimated time: 2 minutes

### Introduction — The reasoning behind our approach

> To understand our methodology, let's start with a simple observation from our dataset.
>
> At the same INRAE station, we found two days with no rainfall and exactly nine and a half hours of high humidity. However, on one day, the recorded leaf wetness was 9.3 hours, while on the other, it was completely zero.
>
> This illustrates why humidity alone is insufficient to estimate leaf wetness.
>
> We therefore adopted a physics-informed machine learning approach, combining meteorological observations with physical knowledge about condensation, evaporation and water accumulation.

### Explain the architecture

Point to the left side of the diagram, then move toward the three models.

> As you can see on the left, our pipeline combines observations from INRAE stations and external meteorological data from Météo-France.
>
> From these observations, we construct two representations of the problem — hourly sequences and daily engineered features.
>
> We then selected three complementary models, each capturing a different aspect of leaf wetness.

Point to M1 — ConvBiGRU.

> Our first model is a ConvBiGRU, combining convolutional and recurrent neural networks.
>
> We chose this architecture because leaf wetness has a memory effect. For example, rainfall during the previous evening can influence wetness the following morning.
>
> The convolutional layers detect local weather patterns, while the bidirectional GRU captures how these conditions evolve over time.

Point to M2 — TCN.

> Our second model is a Temporal Convolutional Network combined with self-attention.
>
> Its role is to capture dependencies at different timescales, from short rainfall events to prolonged overnight condensation. The attention mechanism also allows the model to identify relationships between distant hours.
>
> Both neural networks process 48 hours of meteorological observations, with 49 features per hour and 58 additional daily context features. Together, they contain approximately 1.8 million trainable parameters.

Point to M3 — LightGBM.

> Finally, our third model is LightGBM, a gradient-boosted decision tree model.
>
> We selected it for its ability to capture nonlinear interactions between our 472 engineered daily features, including physical water-balance estimates and historical weather conditions.

### Explain the ensemble and results

Point to the weights and the final two boxes.

> To combine these three models, we optimized their weights using 15-fold spatial and temporal cross-validation, minimizing the mean absolute error.
>
> This resulted in a distribution of 45 percent for ConvBiGRU, 30 percent for TCN and 25 percent for LightGBM.
>
> Our weighted ensemble achieved an MAE of 2.530 hours. An additional correction for completely dry and fully wet days further reduced this error to 2.525 hours.
>
> The entire architecture requires approximately 12 minutes of training on the provided T4 GPU, according to our estimate, well within the six-hour budget.

### Transition to slide 6

> Now that we have presented the overall architecture, let's examine our first original contribution, which focuses on improving the quality and physical relevance of the input data.

———

# Slide 6 — Contribution 1: Humidity correction, frost and coastal influence

Estimated time: 1 minute 45 seconds

### Introduction — Scientific motivation

> Our first contribution was motivated by a simple question. How reliable are the meteorological measurements that we provide to our models?
>
> During our exploratory analysis, we identified several physical and measurement-related phenomena that could influence leaf wetness estimation.
>
> We therefore introduced four main improvements.

### 1. Humidity correction

Point to the diagram on the right.

> First, we addressed humidity sensor calibration.
>
> Under rainy conditions, particularly at night, relative humidity is generally expected to be close to saturation.
>
> However, we observed that some stations consistently reported lower humidity values under these conditions, suggesting possible sensor drift.
>
> We used rainy periods as a natural calibration reference to estimate a correction factor for each station and each year.
>
> We then rescaled the humidity measurements and recalculated the duration of high-humidity periods.
>
> An important aspect of this method is that it requires no leaf wetness labels.

### 2. Frost and freezing physics

Point to the second bullet.

> Second, we introduced freezing indicators.
>
> Leaf wetness sensors can respond differently to liquid water and ice because these two states have very different electrical properties.
>
> Consequently, high humidity below zero degrees Celsius may produce a different sensor response from the same humidity at positive temperatures.
>
> We introduced specific features to help our models distinguish these conditions.

### 3. Coastal influence

Point to the Burkhardt reference and the third bullet.

> Third, we investigated the influence of coastal environments.
>
> This contribution was inspired by the work of Burkhardt in 2010 on hygroscopic particles deposited on leaf surfaces.
>
> Sea salt, particularly sodium chloride, can absorb atmospheric moisture at relative humidity levels of around 75 percent, even before the air reaches saturation.
>
> Since we had no direct measurements of salt deposition, we used geographical distance from the coastline and wind direction as indirect indicators of marine exposure.

### 4. Feature selection

> Finally, we removed certain variables from the neural network inputs, such as raw altitude, that could encourage the models to memorize individual training stations.
>
> Our objective was to improve generalization to unseen geographical locations.

### Measured effect — Ablation study

Point to the blue box at the bottom.

> To evaluate the effectiveness of this contribution, we performed an ablation study.
>
> When we disabled these four improvements together, the cross-validation MAE increased by 0.057 hours, corresponding to approximately three and a half minutes of additional error per day.
>
> This was the largest improvement among our three original contribution groups.
>
> However, because these four modifications were evaluated together in this experiment, we cannot determine their individual contributions from this result alone.

### Transition to the next speaker

> While our first contribution focuses on the reliability of meteorological inputs, our second contribution addresses another challenge — the evolution of leaf wetness measurements themselves over time.

———

# Quick memorization sheet

You don't need to memorize every sentence. Remember the following structure.

### Slide 5

| Keyword | What to explain |
|---|---|
| Motivation | Identical humidity, different wetness |
| Methodology | Physics-informed machine learning |
| ConvBiGRU | Memory and sequential evolution |
| TCN | Multiple timescales and attention |
| LightGBM | Nonlinear physical interactions |
| Inputs | 48 hours × 49 features + 58 daily features |
| Parameters | 1.8 million neural parameters |
| Weights | 45/30/25 through cross-validation |
| Performance | 2.530 → 2.525 hours |
| Training | Approximately 12 minutes estimated on T4 |

### Slide 6

| Keyword | What to explain |
|---|---|
| Humidity | Rain as a natural calibration reference |
| Frost | Different sensor responses to ice and water |
| Coast | Salt absorbs moisture around 75% RH |
| Burkhardt | Scientific inspiration |
| Feature selection | Avoid station memorization |
| Ablation | +0.057 h when disabled |
