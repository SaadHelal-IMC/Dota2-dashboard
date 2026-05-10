# Dota 2 Performance Dashboard

An interactive data dashboard built with Python Dash and Plotly, analyzing player performance across 115 Dota 2 heroes. Created as part of the Data Visualization course at IMC Krems.

## Dataset

Source: [Kaggle – Dota 2 MOBA Dataset](https://www.kaggle.com/datasets/arashnic/dota2game)

The dataset contains ~29,000 player-hero records with win rates, KDA ratios, and game counts, along with hero attribute data (base stats, roles, attack type).

## Dashboard

The dashboard is designed for the management team of a fictional esports organization fielding a Dota 2 roster (coaches, general manager, club owner). It features two interactive filters (Role and Attribute) and four visualizations:

1. **Hero Win Rate vs KDA (Scatter)** — Explores the relationship between KDA and win rate across heroes
2. **Avg KDA & Win Rate by Role (Bar)** — Compares performance metrics across different hero roles
3. **Hero Popularity Treemap** — Shows hero pick distribution grouped by primary attribute
4. **Win Rate Spread by Attribute (Box Plot)** — Reveals performance variance across Strength, Agility, and Intelligence heroes

## Live Demo

Check out the deployed version: https://dota2dashboard.netlify.app/

## Project Structure

```
├── app.py
├── README.md
└── data/
    ├── train1.csv
    ├── train9.csv
    ├── test9.csv
    └── hero_data.csv
```

## Setup

```bash
pip install dash plotly pandas numpy
python app.py
```

Then open http://127.0.0.1:8050 in your browser.

## Tech Stack

- Python
- Dash
- Plotly
- Pandas
