# train_models.R
# Run this ONCE (it downloads ~27 seasons of play-by-play, so expect a few minutes).
# It reuses the cleaning/modeling steps from the milestone report and saves everything
# the Shiny app needs into ./model/.
#
#   Rscript train_models.R        (or open in RStudio and click Source)

#install.packages(c("nflreadr", "tidyverse", "tidymodels", "xgboost", "nnet"))
library(nflreadr)
library(tidyverse)
library(tidymodels)
library(splines)
library(nnet)
library(xgboost)

source("helpers.R")   # FEATURES, CLASS_LEVELS, predict_probs()
dir.create("model", showWarnings = FALSE)

# ---------------------------------------------------------------------------
# Load + clean (same as the report; we also keep the two conversion columns,
# which are NOT used as model features, only for the app's "similar plays" panel)
# ---------------------------------------------------------------------------
seasons = 1999:2025

keep_cols = c("season", "season_type", "game_id", "posteam", "down", "ydstogo",
              "yardline_100", "score_differential", "game_seconds_remaining",
              "half_seconds_remaining", "qtr", "posteam_timeouts_remaining",
              "defteam_timeouts_remaining", "posteam_type", "spread_line", "play_type",
              "fourth_down_converted", "fourth_down_failed", "wind")

FourDown_Full = map_dfr(seasons, function(s) {
  load_pbp(s) |>
    subset(down == 4) |>
    select(all_of(keep_cols)) |>
    as_tibble()
})

FourDown_Clean = FourDown_Full |>
  subset(season_type == "REG" & play_type %in% c("punt", "field_goal", "run", "pass")) |>
  mutate(
    choice     = if_else(play_type %in% c("run", "pass"), "go", play_type),
    choice     = factor(choice, levels = CLASS_LEVELS),
    home       = as.integer(posteam_type == "home"),
    spread_pos = if_else(home == 1, spread_line, -spread_line),
    wind       = coalesce(as.numeric(wind), 0)   # NA (dome / not recorded) -> 0 mph
  ) |>
  drop_na(all_of(FEATURES))

train = subset(FourDown_Clean, season <= 2021)
tune  = subset(FourDown_Clean, season %in% 2022:2023)
test  = subset(FourDown_Clean, season >= 2024)

# ---------------------------------------------------------------------------
# Scoring (same as the report)
# ---------------------------------------------------------------------------
score_model = function(df, model_name) {
  P = as.matrix(df[, c(".pred_field_goal", ".pred_go", ".pred_punt")])
  Y = model.matrix(~ choice - 1, data = df)
  pred_class = factor(CLASS_LEVELS[max.col(P, ties.method = "first")], levels = CLASS_LEVELS)
  scored = mutate(df, .pred_class = pred_class)
  tibble(
    model     = model_name,
    log_loss  = mn_log_loss(scored, choice, .pred_field_goal, .pred_go, .pred_punt)$.estimate,
    brier     = mean(rowSums((P - Y)^2)),
    accuracy  = mean(pred_class == df$choice),
    macro_f1  = f_meas(scored, choice, .pred_class, estimator = "macro")$.estimate,
    go_recall = mean(pred_class[df$choice == "go"] == "go")
  )
}

with_probs = function(df, p) {
  df |> mutate(.pred_field_goal = p[, "field_goal"], .pred_go = p[, "go"], .pred_punt = p[, "punt"])
}

# ---------------------------------------------------------------------------
# Model 1: multinomial logistic regression with splines (tune df on 2022-23)
# ---------------------------------------------------------------------------
make_logit_formula = function(k) {
  as.formula(paste0(
    "choice ~ ns(ydstogo, ", k, ") + ns(yardline_100, ", k, ") + ",
    "ns(score_differential, ", k, ") + ns(game_seconds_remaining, ", k, ") + ",
    "half_seconds_remaining + qtr + posteam_timeouts_remaining + ",
    "defteam_timeouts_remaining + home + spread_pos + wind"))
}

logit_tuning = map_dfr(c(3, 5, 8), function(k) {
  fit = multinom(make_logit_formula(k), data = train, maxit = 1000, trace = FALSE)
  score_model(with_probs(tune, predict_probs(list(logit = fit), "logit", tune)), paste("logit df =", k))
})
best_k = c(3, 5, 8)[which.min(logit_tuning$log_loss)]
logit_fit = multinom(make_logit_formula(best_k), data = train, maxit = 1000, trace = FALSE)

# ---------------------------------------------------------------------------
# Model 2: gradient boosting (tune lr/depth on 2022-23)
# ---------------------------------------------------------------------------
fit_gbm = function(df, lr, depth) {
  boost_tree(trees = 400, learn_rate = lr, tree_depth = depth) |>
    set_engine("xgboost") |>
    set_mode("classification") |>
    fit(choice ~ ., data = select(df, choice, all_of(FEATURES)))
}
booster_probs = function(fit, df) {          # parsnip path, used only for tuning + a sanity check
  as.matrix(predict(fit, select(df, all_of(FEATURES)), type = "prob")) |>
    `colnames<-`(CLASS_LEVELS)
}

set.seed(2026)
gbm_tuning = crossing(lr = c(0.05, 0.1), depth = c(3, 6)) |>
  pmap_dfr(function(lr, depth) {
    fit = fit_gbm(train, lr, depth)
    score_model(with_probs(tune, booster_probs(fit, tune)), paste0("gbm lr = ", lr, ", depth = ", depth)) |>
      mutate(lr = lr, depth = depth)
  })
best_gbm = gbm_tuning |> slice_min(log_loss, n = 1)

gbm_fit        = fit_gbm(train, best_gbm$lr, best_gbm$depth)                              # as in the report
gbm_recent_fit = fit_gbm(subset(FourDown_Clean, season %in% 2018:2023),                   # the report's "next step":
                         best_gbm$lr, best_gbm$depth)                                      # retrain on recent behavior

# ---------------------------------------------------------------------------
# Save models. The booster is saved in xgboost's own format (safe across sessions).
# ---------------------------------------------------------------------------
xgboost::xgb.save(gbm_fit$fit,        "model/gbm.ubj")
xgboost::xgb.save(gbm_recent_fit$fit, "model/gbm_recent.ubj")
saveRDS(logit_fit, "model/logit.rds")

models = list(
  gbm        = xgboost::xgb.load("model/gbm.ubj"),
  gbm_recent = xgboost::xgb.load("model/gbm_recent.ubj"),
  logit      = logit_fit
)

# Sanity check: the app's prediction path must match parsnip's. If this fails,
# the feature order or xgboost version is off, so fix it before using the app.
chk = max(abs(predict_probs(models, "gbm", head(test, 500)) - booster_probs(gbm_fit, head(test, 500))))
stopifnot("App prediction path does not match parsnip" = chk < 1e-4)

# ---------------------------------------------------------------------------
# Evidence shown in the app: test scores + drift table + history
# ---------------------------------------------------------------------------
class_share = prop.table(table(train$choice))
baseline_share = test |>
  mutate(.pred_field_goal = class_share[["field_goal"]],
         .pred_go = class_share[["go"]], .pred_punt = class_share[["punt"]])

test_results = bind_rows(
  score_model(baseline_share, "Class-share baseline"),
  score_model(with_probs(test, predict_probs(models, "logit", test)),      "Multinomial logistic (1999-2021)"),
  score_model(with_probs(test, predict_probs(models, "gbm", test)),        "Gradient boosting (1999-2021)"),
  score_model(with_probs(test, predict_probs(models, "gbm_recent", test)), "Gradient boosting (2018-2023)")
) |> as.data.frame()

history = FourDown_Clean |>
  transmute(season, choice = as.character(choice), across(all_of(FEATURES)),
            fourth_down_converted, fourth_down_failed) |>
  as.data.frame()

drift = history |>
  mutate(`Actual`                          = choice == "go",
         `Model trained 1999-2021`          = predict_probs(models, "gbm", history)[, "go"],
         `Model trained 2018-2023`          = predict_probs(models, "gbm_recent", history)[, "go"]) |>
  group_by(season) |>
  summarise(across(c(Actual, starts_with("Model")), mean), .groups = "drop") |>
  pivot_longer(-season, names_to = "series", values_to = "rate") |>
  as.data.frame()

saveRDS(history, "model/history.rds")
saveRDS(drift,   "model/drift.rds")
saveRDS(list(features = FEATURES, class_levels = CLASS_LEVELS, best_logit_df = best_k,
             best_gbm = as.list(best_gbm[, c("lr", "depth")]), test_results = test_results,
             trained_on = Sys.time()),
        "model/meta.rds")

print(test_results)
message("Done. Now run the app with shiny::runApp()")

