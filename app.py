import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Load & Prepare Data ───────────────────────────────────────────────────────

# Hero ID to name mapping (OpenDota standard IDs)
HERO_NAMES = {
    1:"Anti-Mage",2:"Axe",3:"Bane",4:"Bloodseeker",5:"Crystal Maiden",6:"Drow Ranger",
    7:"Earthshaker",8:"Juggernaut",9:"Mirana",10:"Morphling",11:"Shadow Fiend",
    12:"Phantom Lancer",13:"Puck",14:"Pudge",15:"Razor",16:"Sand King",17:"Storm Spirit",
    18:"Sven",19:"Tiny",20:"Vengeful Spirit",21:"Windranger",22:"Zeus",23:"Kunkka",
    24:"Lina",25:"Lion",26:"Shadow Shaman",27:"Slardar",28:"Tidehunter",29:"Witch Doctor",
    30:"Lich",31:"Riki",32:"Enigma",33:"Tinker",34:"Sniper",35:"Necrophos",36:"Warlock",
    37:"Beastmaster",38:"Queen of Pain",39:"Venomancer",40:"Faceless Void",41:"Skeleton King",
    42:"Death Prophet",43:"Phantom Assassin",44:"Pugna",45:"Templar Assassin",46:"Viper",
    47:"Luna",48:"Dragon Knight",49:"Dazzle",50:"Clockwerk",51:"Leshrac",52:"Nature's Prophet",
    53:"Lifestealer",54:"Dark Seer",55:"Clinkz",56:"Omniknight",57:"Enchantress",
    58:"Huskar",59:"Night Stalker",60:"Broodmother",61:"Bounty Hunter",62:"Weaver",
    63:"Jakiro",64:"Batrider",65:"Chen",66:"Spectre",67:"Ancient Apparition",
    68:"Doom",69:"Ursa",70:"Spirit Breaker",71:"Gyrocopter",72:"Alchemist",
    73:"Invoker",74:"Silencer",75:"Outworld Destroyer",76:"Lycan",77:"Brewmaster",
    78:"Shadow Demon",79:"Lone Druid",80:"Chaos Knight",81:"Meepo",82:"Treant Protector",
    83:"Ogre Magi",84:"Undying",85:"Rubick",86:"Disruptor",87:"Nyx Assassin",
    88:"Naga Siren",89:"Keeper of the Light",90:"Io",91:"Visage",92:"Slark",
    93:"Medusa",94:"Troll Warlord",95:"Centaur Warrunner",96:"Magnus",97:"Timbersaw",
    98:"Bristleback",99:"Tusk",100:"Skywrath Mage",101:"Abaddon",102:"Elder Titan",
    103:"Legion Commander",104:"Techies",105:"Ember Spirit",106:"Earth Spirit",
    107:"Underlord",108:"Terrorblade",109:"Phoenix",110:"Oracle",111:"Winter Wyvern",
    112:"Arc Warden",113:"Monkey King",114:"Dark Willow",115:"Pangolier",
    116:"Grimstroke",117:"Hoodwink",118:"Void Spirit",119:"Snapfire",120:"Mars"
}

# Load all files with performance data (train + test that have wins/kda)
train1 = pd.read_csv("data/train1.csv")
train9 = pd.read_csv("data/train9.csv")
test9 = pd.read_csv("data/test9.csv")
hero_data = pd.read_csv("data/hero_data.csv")

# Combine player performance data
df = pd.concat([train1, train9, test9], ignore_index=True)

# Clean up
df["kda_ratio"] = df["kda_ratio"] / 1000       # scale down from x1000
df["win_rate"] = df["num_wins"] / df["num_games"]

# Add hero metadata
hero_data["primary_role"] = hero_data["roles"].str.split(":").str[0]
hero_data["hero_name"] = hero_data["hero_id"].map(HERO_NAMES)

df = df.merge(
    hero_data[["hero_id", "hero_name", "primary_attr", "attack_type",
               "primary_role", "base_strength", "base_agility",
               "base_intelligence", "move_speed", "attack_range"]],
    on="hero_id", how="left"
)

# Filter out extreme outliers (KDA > 15 or games < 5)
df = df[(df["kda_ratio"] <= 15) & (df["num_games"] >= 5)]

# Friendly labels
ATTR_LABELS = {"str": "Strength", "agi": "Agility", "int": "Intelligence"}
df["attribute"] = df["primary_attr"].map(ATTR_LABELS)

# ── Dash App ──────────────────────────────────────────────────────────────────
app = dash.Dash(__name__)

COLORS = {
    "bg": "#0e1117",
    "card": "#161b22",
    "accent": "#58a6ff",
    "text": "#c9d1d9",
    "muted": "#8b949e",
}

card_style = {
    "backgroundColor": COLORS["card"],
    "borderRadius": "8px",
    "padding": "20px",
    "flex": "1",
}

app.layout = html.Div(
    style={"fontFamily": "'Segoe UI', sans-serif", "backgroundColor": COLORS["bg"],
           "color": COLORS["text"], "padding": "30px", "maxWidth": "1400px", "margin": "0 auto"},
    children=[
        # Header
        html.H1("Dota 2 Performance Dashboard",
                style={"color": COLORS["accent"], "marginBottom": "2px"}),
        html.P("Esports Management Analytics \u00b7 Kaggle Dataset \u00b7 Python Dash",
               style={"color": COLORS["muted"], "fontSize": "14px", "marginTop": "0", "marginBottom": "20px"}),

        # Filters row
        html.Div([
            html.Div([
                html.Label("Primary Role", style={"fontWeight": "bold", "fontSize": "13px",
                           "marginBottom": "4px", "display": "block"}),
                dcc.Dropdown(
                    id="role-filter",
                    options=[{"label": "All Roles", "value": "All"}]
                           + [{"label": r, "value": r} for r in sorted(df["primary_role"].unique())],
                    value="All", clearable=False,
                    style={"width": "200px"},
                ),
            ], style={"marginRight": "20px"}),
            html.Div([
                html.Label("Attribute", style={"fontWeight": "bold", "fontSize": "13px",
                           "marginBottom": "4px", "display": "block"}),
                dcc.Dropdown(
                    id="attr-filter",
                    options=[{"label": "All Attributes", "value": "All"}]
                           + [{"label": v, "value": k} for k, v in ATTR_LABELS.items()],
                    value="All", clearable=False,
                    style={"width": "200px"},
                ),
            ]),
        ], style={"display": "flex", "marginBottom": "25px"}),

        # Row 1
        html.Div([
            html.Div([
                html.H3("1 \u00b7 Hero Win Rate vs KDA",
                        style={"color": COLORS["accent"], "fontSize": "15px", "margin": "0 0 6px"}),
                html.P("Heroes with higher KDA generally have higher win rates, but the "
                       "correlation is not perfect \u2014 some heroes like supports win through "
                       "utility and teamfight impact rather than raw kill/death stats. "
                       "Bubble size represents how many players picked each hero.",
                       style={"color": COLORS["muted"], "fontSize": "12px",
                              "lineHeight": "1.5", "margin": "0 0 10px"}),
                dcc.Graph(id="scatter-wr-kda"),
            ], style={**card_style, "marginRight": "15px"}),

            html.Div([
                html.H3("2 \u00b7 Avg KDA & Win Rate by Role",
                        style={"color": COLORS["accent"], "fontSize": "15px", "margin": "0 0 6px"}),
                html.P("Carry-type roles dominate in KDA, but Support and Initiator roles "
                       "maintain competitive win rates despite lower individual stats \u2014 "
                       "showing that team contribution matters more than personal scorelines "
                       "for winning games.",
                       style={"color": COLORS["muted"], "fontSize": "12px",
                              "lineHeight": "1.5", "margin": "0 0 10px"}),
                dcc.Graph(id="bar-role-stats"),
            ], style=card_style),
        ], style={"display": "flex", "marginBottom": "15px"}),

        # Row 2
        html.Div([
            html.Div([
                html.H3("3 \u00b7 Hero Popularity Treemap",
                        style={"color": COLORS["accent"], "fontSize": "15px", "margin": "0 0 6px"}),
                html.P("Agility and Strength heroes are the most popular picks across all "
                       "players. Within each attribute, a few fan-favorite heroes account for a "
                       "disproportionate share of total games \u2014 useful for coaches prioritizing "
                       "which hero pools to develop.",
                       style={"color": COLORS["muted"], "fontSize": "12px",
                              "lineHeight": "1.5", "margin": "0 0 10px"}),
                dcc.Graph(id="treemap-picks"),
            ], style={**card_style, "marginRight": "15px"}),

            html.Div([
                html.H3("4 \u00b7 Win Rate Spread by Attribute",
                        style={"color": COLORS["accent"], "fontSize": "15px", "margin": "0 0 6px"}),
                html.P("All three attribute types center around a ~56% median win rate in this "
                       "dataset (above 50% due to sampling bias toward experienced players). "
                       "Agility heroes show the widest variance, meaning their performance is "
                       "the most player-dependent \u2014 high skill ceiling but also high risk.",
                       style={"color": COLORS["muted"], "fontSize": "12px",
                              "lineHeight": "1.5", "margin": "0 0 10px"}),
                dcc.Graph(id="box-wr-attr"),
            ], style=card_style),
        ], style={"display": "flex"}),
    ],
)


# ── Callbacks ──────────────────────────────────────────────────────────────────
@app.callback(
    [Output("scatter-wr-kda", "figure"),
     Output("bar-role-stats", "figure"),
     Output("treemap-picks", "figure"),
     Output("box-wr-attr", "figure")],
    [Input("role-filter", "value"),
     Input("attr-filter", "value")],
)
def update_charts(role, attr):
    data = df.copy()
    if role != "All":
        data = data[data["primary_role"] == role]
    if attr != "All":
        data = data[data["primary_attr"] == attr]

    tmpl = "plotly_dark"
    layout_base = dict(
        paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
        margin=dict(l=40, r=20, t=30, b=40), height=370,
        font=dict(size=11),
    )

    # ── Chart 1: Scatter ──────────────────────────────────────────────────────
    hagg = data.groupby(["hero_name", "attribute", "primary_role"]).agg(
        avg_wr=("win_rate", "mean"),
        avg_kda=("kda_ratio", "mean"),
        picks=("hero_name", "count"),
    ).reset_index()

    fig1 = px.scatter(
        hagg, x="avg_kda", y="avg_wr", color="primary_role",
        size="picks", hover_name="hero_name",
        labels={"avg_kda": "Avg KDA", "avg_wr": "Avg Win Rate", "primary_role": "Role"},
        template=tmpl, color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig1.update_layout(**layout_base, legend=dict(orientation="h", y=-0.2))

    # ── Chart 2: Horizontal grouped bar ───────────────────────────────────────
    ragg = data.groupby("primary_role").agg(
        avg_kda=("kda_ratio", "mean"),
        avg_wr=("win_rate", "mean"),
    ).reset_index().sort_values("avg_kda", ascending=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        name="Avg KDA", y=ragg["primary_role"], x=ragg["avg_kda"],
        orientation="h", marker_color="#66d9a0",
    ))
    fig2.add_trace(go.Bar(
        name="Avg Win Rate", y=ragg["primary_role"], x=ragg["avg_wr"],
        orientation="h", marker_color="#79c0ff",
    ))
    fig2.update_layout(**layout_base, barmode="group",
                       legend=dict(orientation="h", y=-0.2),
                       xaxis_title="Value", yaxis_title="")

    # ── Chart 3: Treemap ──────────────────────────────────────────────────────
    hagg2 = data.groupby(["attribute", "hero_name"]).agg(
        total_games=("num_games", "sum"),
        avg_wr=("win_rate", "mean"),
    ).reset_index()

    fig3 = px.treemap(
        hagg2, path=["attribute", "hero_name"], values="total_games",
        color="avg_wr", color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0.55, template=tmpl,
    )
    fig3.update_layout(paper_bgcolor=COLORS["card"],
                       margin=dict(l=10, r=10, t=30, b=10), height=370)

    # ── Chart 4: Box plot ─────────────────────────────────────────────────────
    fig4 = px.box(
        data, x="attribute", y="win_rate", color="attribute",
        labels={"win_rate": "Win Rate", "attribute": "Primary Attribute"},
        template=tmpl,
        color_discrete_map={
            "Strength": "#f47068", "Agility": "#66d9a0", "Intelligence": "#79c0ff"
        },
    )
    fig4.update_layout(**layout_base, showlegend=False)

    return fig1, fig2, fig3, fig4


if __name__ == "__main__":
    app.run(debug=True)
