# Litany – Data-Driven Emotional State Modeling in Music

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Aesthetics
plt.style.use("dark_background")
sns.set_theme(style="darkgrid", palette="mako")


# Load dataset
df = pd.read_csv("dataset.csv")

# remove junk index column if present
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

## preprocessing
# keep only rows with complete emotional/audio features
df = df.dropna(subset=[
    "valence", "energy", "acousticness",
    "danceability", "tempo", "mode", "artists"
]).reset_index(drop=True)


## Pseudo-time: sequence index per artist
# since no real timestamps exist, we treat song order as time
df = df.sort_values(by=["artists"]).reset_index(drop=True)
df["sequence_index"] = df.groupby("artists").cumcount()


## Feature selection for ML (emotional + sonic features)
features = ["valence", "energy", "acousticness", "danceability","tempo"]
X = df[features].values

# Feature scaling (important for GMM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


## A. unsupervised learning: Gaussian Mixture Model
# number of latent emotional states to learn
n_states = 6

gmm = GaussianMixture(
    n_components=n_states,
    covariance_type="full",
    random_state=42
)

# assign each song to a learned latent state
df["latent_state"] = gmm.fit_predict(X_scaled)

# Compute mean emotional profile per learned state
state_profiles = (df.groupby("latent_state")[features].mean())
print("\nMean feature values per latent state:\n")
print(state_profiles)

# Post-hoc Jungian interpretation of learned states
def interpret_state_as_jungian(row):
    v = row["valence"]
    e = row["energy"]
    a = row["acousticness"]

    if v < 0.4 and e > 0.7:
        return "Shadow"
    if v > 0.6 and e > 0.7:
        return "Hero"
    if v > 0.6 and e < 0.4:
        return "Innocent"
    if e < 0.4 and a > 0.6:
        return "Sage"
    if 0.4 <= v <= 0.6 and e < 0.4:
        return "Caregiver"
    if v > 0.6 and 0.4 <= e <= 0.7:
        return "Lover"
    return "Explorer"

state_to_archetype = state_profiles.apply(
    interpret_state_as_jungian,
    axis=1
)

print("\nLatent state → Jungian archetype mapping:\n")
print(state_to_archetype)

# assign Jungian archetypes back to each song (via latent state)
df["jungian_archetype"] = df["latent_state"].map(state_to_archetype)


# Plot 1: Learned emotional states in valence–energy space with jungian archetypes
plt.figure(figsize=(8, 8))
sns.scatterplot(
    data=df,
    x="valence",
    y="energy",
    hue="jungian_archetype",
    alpha=0.35,
    s=20
)
plt.title("Emotional Space with Jungian Archetypes")
plt.xlabel("Valence (Negative → Positive)")
plt.ylabel("Energy (Calm → Intense)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()

# Plot 2: Distribution of learned states
plt.figure(figsize=(9, 5))
df["jungian_archetype"].value_counts().plot(kind="bar")
plt.title("Global Distribution of Jungian Archetypes")
plt.xlabel("Archetype")
plt.ylabel("Track Count")
plt.tight_layout()
plt.show()

# Plot 3: Feature correlation heatmap
plt.figure(figsize=(7, 6))
sns.heatmap(
    df[features].corr(),
    annot=True,
    fmt=".2f",
    cmap="magma"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()


## Global emotional drift
# average emotional features at each sequence position
sequence_emotion = (
    df.groupby("sequence_index")[features]
    .mean()
    .reset_index()
)

plt.figure(figsize=(10, 6))
plt.plot(sequence_emotion["sequence_index"],
         sequence_emotion["valence"], label="Valence")
plt.plot(sequence_emotion["sequence_index"],
         sequence_emotion["energy"], label="Energy")
plt.plot(sequence_emotion["sequence_index"],
         sequence_emotion["acousticness"], label="Acousticness")

plt.title("Global Emotional Drift Across Artist Sequences")
plt.xlabel("Sequence Progression")
plt.ylabel("Mean Value")
plt.legend()
plt.tight_layout()
plt.show()


## B. markov transition model
# transitions are computed along artist-specific sequences
df = df.sort_values(by=["artists", "sequence_index"])

transitions = []
for _, group in df.groupby("artists"):
    states = group["latent_state"].tolist()
    for i in range(len(states) - 1):
        transitions.append((states[i], states[i + 1]))

transition_df = pd.DataFrame(transitions, columns=["from", "to"])

# transition count matrix
transition_matrix = pd.crosstab(
    transition_df["from"],
    transition_df["to"]
)

# convert counts to probabilities
transition_probs = transition_matrix.div(
    transition_matrix.sum(axis=1), axis=0
)

# Plot 4: Markov transition heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(
    transition_probs,
    cmap="magma",
    annot=True,
    fmt=".2f",
    linewidths=0.5
)
plt.title("Markov Transition Probabilities (Learned States)")
plt.xlabel("Next State")
plt.ylabel("Current State")
plt.tight_layout()
plt.show()

print("\nMost likely next state from each current state:\n")
print(transition_probs.idxmax(axis=1))


## sequence based forecasting
# predict next global valence from recent emotional trend
X_seq = sequence_emotion[["energy", "acousticness"]]
y_valence = sequence_emotion["valence"]

X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_valence, test_size=0.2, random_state=42
)

reg = LinearRegression().fit(X_train, y_train)

# predict one step ahead
latest_features = X_seq.iloc[-1].values.reshape(1, -1)
pred_valence = reg.predict(latest_features)[0]

# Plot 5: Forecast overlay
plt.figure(figsize=(10, 5))
plt.plot(sequence_emotion["sequence_index"],
         sequence_emotion["valence"],
         label="Observed Valence")
plt.scatter(
    sequence_emotion["sequence_index"].iloc[-1] + 1,
    pred_valence,
    color="red",
    label="Predicted Next Valence"
)

plt.title("Global Valence Trend + Forecast")
plt.xlabel("Sequence Index")
plt.ylabel("Valence")
plt.legend()
plt.tight_layout()
plt.show()

print("\nPredicted next global emotional state:")
print(f"Valence ≈ {pred_valence:.3f}")