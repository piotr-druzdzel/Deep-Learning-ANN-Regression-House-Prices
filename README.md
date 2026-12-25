# What is a house in King County worth?

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Regression-House-Prices/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Regression-House-Prices/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

**A small neural network that prices houses in and around Seattle, tested the way it would be used: trained on past sales, judged on the two months that follow, and compared with a rule of thumb, ridge regression and gradient boosting.**

The analysis is in [one notebook](king_county_house_prices.ipynb) that runs in two to three minutes on a laptop. The data are 21,613 homes sold between May 2014 and May 2015.

![Map of King County made of 21,613 dots, one for each sale, coloured by what the network would charge for the same 1,920 square foot house at that place. The darkest dots are in Medina, Bellevue and central Seattle, the lightest in the south around Kent, Auburn and Federal Way.](images/same-house.png)

## In short

- **The network is off by 8.3% for a typical house**, $38,178, and gets 57.5% of the houses right to within 10%. The local rule of thumb, price per square foot in the zip code times the area, is off by 14.7%.
- **Gradient boosting is just as good.** It scores 8.5%, and the difference between the two is within the noise. Averaging them gives a small gain, to 8.2%.
- **Location matters most.** Without it the network's error more than doubles, from 8.2% to 18.8% in the validation months. The same ordinary house costs $246K in the cheapest zip code and $911K in the dearest.
- **A model lags behind a rising market.** Prices of comparable houses rose by 9% between January and May 2015, and the estimates for April and May come out 2.6% too low, in and around Seattle 4.3%.
- **Expensive houses are hard.** Between $450,000 and $650,000 the typical error is 7.3%. Above $2 million it is 15.0%, or $455,762.

"Typical error" here is the median of the absolute error in percent of the price paid.

## Findings

### 1. The network and gradient boosting are level

![Dot plot of the median error of five methods on the test months: rule of thumb 14.7%, ridge regression 10.1%, gradient boosting 8.5%, neural network 8.3%, and the average of the last two 8.2%. Lighter dots show each of the six validation months.](images/models.png)

| Test on April and May 2015 | Median error | Mean error | Within 10% | Median error, $ | R² |
|:--|--:|--:|--:|--:|--:|
| Rule of thumb | 14.7% | 18.8% | 36.5% | $67,217 | 0.769 |
| Ridge regression | 10.1% | 13.4% | 49.6% | $46,015 | 0.866 |
| Gradient boosting | 8.5% | 11.8% | 56.9% | $39,305 | 0.902 |
| Neural network | 8.3% | 11.7% | 57.5% | $38,178 | 0.908 |
| Network and boosting, averaged | 8.2% | 11.6% | 57.4% | $38,992 | 0.908 |

All methods get the same information about a house. The network beats ridge regression by 1.75 percentage points of mean error (95% interval 1.49 to 2.03). Its lead over boosting is 0.15 points, with an interval from -0.04 to 0.33 that includes zero, and in the validation months each of the two was ahead three times out of six. Their average beats the network alone by 0.11 points (0.02 to 0.21): real, but too small to matter to a buyer.

Luck plays little part. Five networks trained from different random seeds have median errors between 8.2% and 8.4%, and their estimates for the same house differ by 0.8% at the median.

### 2. Location matters most, and the network has to be shown the map

![Median error in the validation months by what the model is told about the location. With nothing, ridge regression, boosting and the network are off by 20.7%, 18.0% and 18.8%; with everything, by 9.6%, 8.3% and 8.2%.](images/location.png)

The zip code alone more than halves the error of every model. Coordinates are a harder test: they are two smooth numbers, while prices change within a few hundred metres of a lake shore. Trees cut the map into rectangles and cope well (8.5%). The network does worse on plain coordinates (9.0%), and catches up (8.3%) when it also gets them as sines and cosines with wavelengths of 40, 20, 10 and 5 km.

The map at the top shows what it learned: the price of one ordinary house, 1,920 square feet with 3 bedrooms, built in 1975, at the place of every sale in the data. The dearest zip code, 98039, is Medina. The 5 houses of up to 2,000 square feet that were sold there went for $787,500 to $940,000, so the $911K of the network is realistic.

### 3. The market moved, and the estimates fell behind

![Two charts over the months. The price level of comparable houses stays within 2% of May 2014 until January 2015 and reaches +11.5% in May 2015. The bias of the network is about -1% until January and between -2.3% and -3.7% from February on.](images/market.png)

The upper line is the price of comparable houses, which leaves out changes in the mix of houses sold. Before training, every past price is raised to the level of the last training month. That covers the past rise, but what the market does next is not in past sales, and in a rising market every method here comes out too low.

![Map of the median signed error by zip code. Most of the circles in and around Seattle in the west are orange, meaning too low; those in the east are grey or light blue.](images/error-map.png)

The lag is not the same everywhere. The estimates are too low in 51 of the 63 zip codes with at least 15 test sales, by 4.3% in Seattle and its nearest suburbs (zip codes 981xx) and by 1.2% in the rest of the county. Prices explain why: from January to May they rose by 11.7% in the first area and by 7.0% in the second.

### 4. Mid-priced houses are easiest, and some sales no model can explain

![Median error of the network by price paid, in percent and in dollars: from 10.1% and $25,975 below $300,000, down to 7.3% between $450,000 and $650,000, and up to 15.0% and $455,762 above $2 million.](images/bands.png)

In percent, the error is smallest in the middle of the market, where most sales are. In dollars it grows with the price. Only 30 test sales are above $2 million, so the last bar is a rough figure.

The hardest cases are houses sold twice. In the data 176 houses changed hands more than once, with a median gain of 54% within 178 days. The file describes every one of them identically at both sales, so whatever was done to the house in between, most likely a renovation, is invisible. On the 58 test sales of this kind the typical error is 14.8%, against 8.2% for the others.

### 5. A random split would have flattered the result

Shuffling all sales and holding some out is the usual shortcut. On five random splits a single network has a typical error of 7.9% on average, and never more than 8.1%. On April and May, a single network is off by 8.4%. A random split lets the model learn the price level of April from other sales in April, which nobody has who estimates a price today.

## Method

```mermaid
flowchart LR
    data["21,613 sales<br/>May 2014 to May 2015"] --> past["May 2014 to March 2015<br/>18,736 sales"]
    data --> test["Test: April and May 2015<br/>2,877 sales, no settings tuned on them"]
    past --> walk["Validation: October to March<br/>each month predicted from<br/>the months before it"]
    walk --> choice["Settings and description<br/>of the location"]
    choice --> fit["Prices raised to the level<br/>of March, models fitted again"]
    past --> fit
    fit --> score["Errors in percent and dollars"]
    test --> score
```

- **Target:** the logarithm of the price, so that an error of 10% counts the same for a cottage and a villa.
- **Features:** areas, rooms, floors, grade, condition, view, waterfront, year of construction and of the last building work, zip code, coordinates and their waves. Not the identifier, and nothing derived from the price of the house.
- **Network:** two hidden layers of 128 and 64 units in PyTorch, dropout of 10%, 40 epochs of AdamW with a learning rate that falls to zero. Five seeds are averaged.
- **Gradient boosting:** 600 trees with 15 leaves in scikit-learn, also averaged over five seeds, without its default early stopping, which ends the training too soon here.
- **Price level:** a regression of the log price on the features and one effect per month, always estimated on the training sales only.
- **Intervals:** paired bootstrap over the test sales, 2,000 resamples.

## Limits

- One county and thirteen months, more than ten years ago. The numbers say nothing about prices today or elsewhere.
- One test period in a rising market. In a falling one, the same lag would make the estimates too high.
- The test months were looked at more than once: after the first look, gradient boosting got the same averaging over five seeds as the network, to make the comparison fair. No setting was tuned on them.
- The settings were tuned lightly, on the validation months. A longer search could move the network or boosting ahead by a few tenths of a point.
- The price level is one number for the whole county. Finding 3 suggests one per area, but the idea comes from the test months, so testing it fairly would need later sales.
- The features are a short record of the house. The state of the interior, a renovation between two sales or the circumstances of a sale are not in it.

## Data

[House sales in King County](https://www.openml.org/d/42092), OpenML dataset 42092, a copy of [House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), published on Kaggle by the user harlfoxem in 2016. Both sources give the licence as CC0, public domain (OpenML: "CC0 Public Domain"). Neither asks for a specific citation.

The data are not part of this repository. The notebook downloads the file from OpenML on its first run, checks its SHA-256 checksum, and keeps it in `data/`, which git ignores.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # download the data, run the notebook, rewrite the charts and results/summary.json
make ci           # lint (the notebook included), types and tests
```

No GPU is needed. Every chart and every result in this README is written by the notebook, and a test checks that the README quotes `results/summary.json` correctly. On another type of processor the last digits can differ slightly.

## Project structure

```
king_county_house_prices.ipynb      the analysis
src/house_prices/data.py            download with checksum, reading and cleaning the sales
src/house_prices/features.py        what the models see: scaling, zip codes, location waves; the rule of thumb
src/house_prices/market.py          monthly price level of comparable houses
src/house_prices/network.py         the neural network in PyTorch, as a scikit-learn estimator
src/house_prices/evaluate.py        errors in percent and dollars, by price band, and paired differences
tests/                              tests of the helpers, and of the numbers in this README
results/summary.json                the numbers quoted above, written by the notebook
images/                             the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The house sales are not covered by it: they are downloaded from OpenML, which lists them as CC0 (public domain).
