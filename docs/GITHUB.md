# Upload this code repository

The prepared directory is a local Git repository on branch `main`. It has no configured remote and no initial commit. Create an empty GitHub repository, then run the following from this directory after reviewing the files:

```bash
git status --short
git add .
git diff --cached --stat
git commit -m "Initial public code release"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

Replace the account and repository placeholders with your repository URL. Authenticate using your normal GitHub workflow. The repository includes a CPU-only GitHub Actions workflow; it does not load models, access secrets, or run paid evaluations.

Keep benchmark CSVs, model weights, credentials, and generated results outside the commit. The included `.gitignore` covers their documented locations. If adding these materials in a later release, determine their release terms separately and use an appropriate data/model hosting route.
