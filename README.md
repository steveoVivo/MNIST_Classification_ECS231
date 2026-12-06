# MNIST_Classification_ECS231
Using LDA, PCA, and LDA + PCA to classify MNIST Digits

This repository is the final project of Steven Shoemaker for UC Davis' Fall 2026 ECS 231 class.

## Setup
This project requires Python 3.11 to run the code. A virtual environment is reccomended, and it is referenced in these setup instructions.

With conda, project setup only takes one line:

1. From the top-level of the local repository, run `conda env create -f environment.yml`

This should create a whole new venv by the name of `mnist-lda`

This environment variable should be referenced regardless of how you set up the project.

## Project Runtime
The whole project (training, inference of the 10,000 MNIST test data images, and generation of result tables and averages) also runs on a single command (assuming your environment is activated). From the top-level of the project, run:

1. `conda activate mnist-lda`
2. `python training/train.py`

The project should take ~3 minutes to run as it trains the three models listed in `models.py`. They are trained and tested, and all results are placed in the `results/` folder.

## Live Demo
Model information used to perform inference is exported to JSON data, and used in a website to create real-time guesses based on a user input drawing.

The website is linked [here][https://steveovivo.github.io/MNIST_Classification_ECS231/] or (https://steveovivo.github.io/MNIST_Classification_ECS231/).

All code used to generate this website is stored as TypeScript files in the `src/` folder.