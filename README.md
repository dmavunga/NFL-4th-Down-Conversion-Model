# NFL-4th-Down-Conversion-Model
Prediction model built on historical NFL play-by-play data to predict when NFL coaches/teams go for it on 4th down.

Using NFLFastR historical dataset from 1999-2021

Helpful Context links:
https://nflfastr.com/articles/beginners_guide.html
https://github.com/nflverse/nflfastR


# Final Report: 
'Predicting NFL Fourth Downs Final Project Report (2).pdf'

# Model Context:
helpers.R is used for defining the 11 model features, converting coach-friendly inputs into those features (e.g. "Q3, 3:45 left") and runs predictions.

train_models.R is used for retreiving the data, cleaning/preprocessing and building models (prepares for app).

app.R is the Shiny app to visualize a coaching simulation of the models and project.

