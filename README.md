## Litany: Data-Driven Emotional State Modeling in Music

This project explores whether latent emotional states can be learned from musical features without predefined labels.
Using unsupervised learning, songs are embedded into an emotional feature space and clustered into latent states, which are then interpreted through a Jungian archetypal lens. <br>

This was built as an exploratory analysis, not a production system.

### Methods
- Gaussian Mixture Models to learn latent emotional states.
- Feature scaling across valence, energy, acousticness, danceability, tempo.
- Markov transition modeling across artist-specific sequences.
- Linear regression for short-horizon emotional forecasting.

### Key Observations
- Learned emotional states exhibit high self-persistence.
- Strong negative correlation between energy and acousticness.
- Global emotional drift shows increasing variance across sequence depth. <br><br><br>

#### _Note:_
This project is intentionally self-contained.
No further expansion is planned.
