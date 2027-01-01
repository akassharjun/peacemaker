<p align="center">
  <img src="ui/peace_maker_ui/assets/images/peacemaker-logo.png" alt="PeaceMaker" width="320">
</p>

<p align="center">
  <b>Paying organisations fairly for training a machine learning model together.</b><br>
  My BSc Computer Science dissertation, 2021 to 2022.
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1bb05WTNSgj42xEbE7MH6LKW1mtOMs9rl/view?usp=sharing">Read the thesis</a> ·
  <a href="https://github.com/akassharjun/peacemaker/wiki/Project-Brief">Project brief</a> ·
  <a href="#how-a-training-round-works">How it works</a> ·
  <a href="#run-it">Run it</a>
</p>

## The problem

Say a few hospitals or banks want to train a model together. Federated learning lets them do that without sharing their data: each one trains on its own data, and only the models get combined.

But they also compete with each other. Everyone gets the same final model, so an organisation with great data could end up helping a rival that added very little. Why would it join?

PeaceMaker is a prototype of one answer. Every organisation pays a fee to take part, the system measures how much each one contributed, and the fees are paid back out based on that.

## How a training round works

```mermaid
flowchart TD
    A[Each organisation pays a participation fee] --> B[Fees go into one budget]
    B --> C[Each organisation gets a copy of the global model]
    C --> D[Each one trains its copy on its own data]
    D --> E[Measure each contribution]
    E --> F[Split the budget by contribution]
    D --> G[Average the models into a new global model]
    G --> H[Test and save the global model]
```

Each organisation's payout is its share of the total contribution:

$$\text{payout} = \frac{\text{contribution}}{\text{total contribution}} \times \text{budget}$$

Anyone below the minimum contribution gets nothing, and their score is left out of the total.

You can measure contribution in two ways:

- **By test score:** the accuracy, precision, recall or F1 score of the organisation's own model.
- **By Shapley Value:** an idea from game theory. It looks at how much the combined model improves when an organisation joins, averaged over every order they could join in. If the model gets worse, that counts as zero.

The Shapley Value part is also available as a Python package, [ShapleyValueFL](https://github.com/akassharjun/ShapleyValueFL).

### Example

Here are two one-epoch test rounds with four organisations, each paying a fee of 100, so the budget was 400. Org A and Org B were given bad data on purpose. The minimum contribution was 50% for the accuracy round and 10% for the Shapley Value round.

| Organisation | Data | Accuracy | Payout by accuracy | Shapley Value | Payout by Shapley Value |
| --- | --- | ---: | ---: | ---: | ---: |
| Org A | Bad | 11.0% | 0.00 | 0.025 | 0.00 |
| Org B | Bad | 11.4% | 0.00 | 0.029 | 0.00 |
| Org C | Good | 63.3% | 185.30 | 0.262 | 193.26 |
| Org D | Good | 73.3% | 214.70 | 0.280 | 206.74 |

## What's in the repo

| Folder | What it does | Built with |
| --- | --- | --- |
| [`api/`](api) | Serves results and settings, and queues training jobs | FastAPI, MongoDB, RabbitMQ |
| [`fl-core/`](fl-core) | Waits for jobs, then runs the training, scoring and payouts | PySyft, PyTorch, scikit-learn |
| [`ui/`](ui/peace_maker_ui) | Dashboard project files. The Dart source (`lib/`) is missing, so it can't be built | Flutter |

```mermaid
flowchart LR
    UI[Dashboard] -->|HTTP| API
    API -->|training job| Q[(RabbitMQ)]
    Q --> Core[Training worker]
    Core -->|results| DB[(MongoDB)]
    API <-->|settings and results| DB
```

<details>
<summary>Design diagram from the thesis project</summary>
<br>
<img src="assets/components.png" alt="Three layers. Presentation: a Flutter app. Logic: a FastAPI service with training, payment and contribution modules. Data: MongoDB." width="600">
</details>

## Run it

This is 2022 research code, and some of its libraries are now very old. The versions below have been tested together. The training worker needs **Linux on an Intel or AMD processor**.

You also need [Docker](https://docs.docker.com/get-docker/) and [Conda](https://conda-forge.org/download/).

**1. Start MongoDB and RabbitMQ**

```bash
docker run -d --name peacemaker-mongo -p 127.0.0.1:27017:27017 mongo:7
docker run -d --name peacemaker-rabbit -p 127.0.0.1:5672:5672 rabbitmq:3-alpine
```

**2. Start the API**

```bash
cd api
conda create -y -n peacemaker-api -c conda-forge python=3.9
conda activate peacemaker-api
pip install fastapi==0.78.0 uvicorn==0.17.6 mongoengine==0.24.1 "pymongo<4.9" pika==1.2.1
uvicorn main:app --port 8000
```

The API docs are then at <http://localhost:8000/docs>.

**3. Set up the worker**

In a new terminal, from the root of the repo:

```bash
cd fl-core
conda create -y -n peacemaker-core -c conda-forge python=3.7 av=8 psutil=5.7.0 "setuptools<60" pip git gcc_linux-64 gxx_linux-64
conda activate peacemaker-core
pip install torch==1.4.0 torchvision==0.5.0
pip install syft==0.2.9 scikit-learn==1.0.2 mongoengine==0.24.1 pika==1.2.1 tqdm \
  "markupsafe<2.1" "jinja2<3.1" "itsdangerous<2.1" "werkzeug<2.1" "protobuf<3.21" \
  gitpython joblib click
pip install --no-deps modelstore==0.0.74
```

`modelstore` goes in separately because it asks for a newer `requests` than PySyft allows.

**4. Download MNIST and add the organisations**

The download link built into this old version of `torchvision` is dead, so this uses a mirror. Still in `fl-core`:

```bash
python - <<'EOF'
from torchvision.datasets import MNIST

mirror = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST.resources = [(mirror + url.split("/")[-1], md5) for url, md5 in MNIST.resources]
MNIST("../data", download=True)

from db.database_manager import Organization

for name in ["Org A", "Org B", "Org C", "Org D"]:
    Organization(name=name).save()
EOF
```

**5. Save the settings, then start the worker**

The worker reads the newest settings when it starts, and it won't start without any. Restart it after you change them.

```bash
curl -X POST localhost:8000/fl-config -H "Content-Type: application/json" -d '{
  "batch_size": 1000,
  "test_batch_size": 1000,
  "learning_rate": 0.1,
  "epochs": 1,
  "evaluation_metric": 1,
  "participation_fee": 100,
  "minimum_contribution_value": 50
}'

mkdir -p model-store
python core.py
```

Trained models are saved in `model-store`. The round fails at the end if that folder is missing.

`evaluation_metric` is 1 for accuracy, 2 for precision, 3 for F1 score, 4 for recall and 5 for Shapley Value. `minimum_contribution_value` is a percentage.

**6. Train**

In another terminal:

```bash
curl -X POST localhost:8000/initiate-training
```

The worker prints a "Logging error" at the start of each job. You can ignore it.

## API

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/fl-config` | List saved settings, newest first |
| `POST` | `/fl-config` | Save new settings |
| `POST` | `/initiate-training` | Queue a training round |
| `GET` | `/training-rounds` | List training rounds |
| `GET` | `/training-rounds/{org_id}` | Show one organisation's fee, contribution and payout in each round |
| `GET` | `/global-models` | List global models with their test scores |

## Good to know

- **It's a simulation.** The organisations are PySyft virtual workers on one machine, and the payments are only numbers in a database.
- **Org A and Org B get bad data on purpose.** The worker mixes up their images so they no longer match their labels, to show what happens to a poor contributor. Any organisation named Org E pays the fee but doesn't train.
- **It isn't secure.** The API has no login and accepts requests from any website, so don't put it on the internet.

## References

- Kairouz et al. (2021), [Advances and Open Problems in Federated Learning](https://arxiv.org/abs/1912.04977)
- Zeng et al. (2021), [A Comprehensive Survey of Incentive Mechanism for Federated Learning](https://arxiv.org/abs/2106.15406)
- Zhan et al. (2021), A Survey of Incentive Mechanism Design for Federated Learning, IEEE Transactions on Emerging Topics in Computing
