# Spectral Projection Aligned with Residual Quantiles for Time-Series Conformal Prediction

SPARQ constructs prediction intervals around a point forecast using its residual history. During warm training it learns a density-weighted spectral projection of causal residual features and fits a non-crossing quantile head. At prediction time the representation stays fixed and adaptive conformal inference updates the queried tail probabilities after observing each response.

![SPARQ training and prediction workflow](assets/framework.png)

## Installation and data

Obtain the [official ResCP repository](https://github.com/RobertoNeglia/reservoir-conformal-prediction) with its data and forecast caches. From the SPARQ directory, the following commands assume the two repositories are siblings and the ResCP checkout is named `reservoir-conformal-prediction`.

```bash
conda env create -f ../reservoir-conformal-prediction/environment.yaml
conda activate rescp_env
python -m pip install -r requirements.txt
```

Keep the upstream directory layout. SPARQ uses its dataset readers, cached residuals, target masks, run configurations and split indices. Solar, Beijing air quality and Rome electricity use the upstream data directory. The Exchange benchmark uses the upstream tsl loader. Base forecasting models do not need retraining.

## Reproducing results

Run the Exchange–GRU test scenario for SPARQ and the Full-QR and PCA-QR ablations:

```bash
python main.py --rescp-root ../reservoir-conformal-prediction --scenario E07
```

Use `--scenario all` to evaluate all twelve combinations of the four datasets and GRU, Transformer and ARIMA. Use `--method SPARQ` for the proposed method alone. The default stage is the official test split. The other evaluation windows are available through `--stage confirm` and `--stage dev`.

Each result row gives empirical coverage, mean interval width, Winkler score and the valid observation count. All methods target 90% coverage. The scenario configuration records the forecast cache, warm length, evaluation windows and selected lags. The main experiment reuses the frozen memory settings. The warm-only selection procedure is available as `models.selection.select_memory(ctx)`.

## Citation and acknowledgements

Please cite *Spectral Projection Aligned with Residual Quantiles for Time-Series Conformal Prediction* when using SPARQ. Publication details are pending.

We thank Roberto Neglia, Andrea Cini, Michael M. Bronstein and Filippo Maria Bianchi for [ResCP: Reservoir Conformal Prediction for Time Series Forecasting](https://arxiv.org/abs/2510.05060), ICLR 2026. We use their benchmark organization, dataset loading and preprocessing conventions, forecast residual caches and split definitions. Please cite ResCP and the original data providers when using these benchmarks.

## License

See [LICENSE](LICENSE) for the scope of the ResCP MIT notice and the status of the SPARQ code. Obtain third-party datasets and forecasting artifacts from their upstream distributors under their respective terms.
