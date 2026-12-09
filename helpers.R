# helpers.R
# Shared by train_models.R and app.R. Base R only, so it is easy to test.

FEATURES <- c("ydstogo", "yardline_100", "score_differential", "game_seconds_remaining",
              "half_seconds_remaining", "qtr", "posteam_timeouts_remaining",
              "defteam_timeouts_remaining", "home", "spread_pos", "wind")

CLASS_LEVELS <- c("field_goal", "go", "punt")

# Plain-English groups of features. When we explain a call we "reset" one whole
# group at a time to what a typical 4th down looks like, and see how much the
# chance of going for it moves.
FACTOR_GROUPS <- list(
  distance       = "ydstogo",
  field_position = "yardline_100",
  score          = "score_differential",
  clock          = c("game_seconds_remaining", "half_seconds_remaining", "qtr"),
  timeouts       = c("posteam_timeouts_remaining", "defteam_timeouts_remaining"),
  context        = c("home", "spread_pos"),
  weather        = "wind"
)

# ---------------------------------------------------------------------------
# 1. Turning coach-friendly inputs into the model's features
# ---------------------------------------------------------------------------

# nflfastR convention: half_seconds_remaining is 900 + quarter time in Q1/Q3,
# and just the quarter time in Q2/Q4. Overtime (qtr = 5) is treated as one period.
clock_to_seconds <- function(qtr, mins, secs) {
  q_secs <- mins * 60 + secs
  if (qtr <= 4) {
    game <- (4 - qtr) * 900 + q_secs
    half <- if (qtr %in% c(1, 3)) 900 + q_secs else q_secs
  } else {
    game <- q_secs
    half <- q_secs
  }
  c(game_seconds_remaining = game, half_seconds_remaining = half)
}

# side = "own" (ball on your own side) or "opp" (opponent's side); yard = 1..50.
# yardline_100 is the distance to the opponent's end zone.
# wind is in mph; use 0 for no wind / indoors (the data has NA there, and the
# training script converts NA to 0 so the app and the models agree).
build_situation <- function(qtr, mins, secs, ydstogo, side, yard, margin,
                            to_off, to_def, home, spread, wind = 0) {
  clk <- clock_to_seconds(qtr, mins, secs)
  data.frame(
    ydstogo                    = ydstogo,
    yardline_100               = if (side == "own") 100 - yard else yard,
    score_differential         = margin,
    game_seconds_remaining     = clk[["game_seconds_remaining"]],
    half_seconds_remaining     = clk[["half_seconds_remaining"]],
    qtr                        = qtr,
    posteam_timeouts_remaining = to_off,
    defteam_timeouts_remaining = to_def,
    home                       = as.integer(home),
    spread_pos                 = spread,
    wind                       = wind
  )
}

# ---------------------------------------------------------------------------
# 2. Prediction (same code path for all three saved models)
# ---------------------------------------------------------------------------

# models: list with $gbm, $gbm_recent (xgb.Booster) and $logit (multinom)
# key:    which one to use
# Returns a matrix with columns field_goal, go, punt.
predict_probs <- function(models, key, newdata) {
  newdata <- as.data.frame(newdata)
  if (key == "logit") {
    p <- predict(models$logit, newdata = newdata, type = "probs")
    if (is.null(dim(p))) {   # a single row comes back as a named vector
      p <- matrix(p, nrow = nrow(newdata), byrow = TRUE, dimnames = list(NULL, names(p)))
    }
  } else {
    m <- as.matrix(newdata[, FEATURES, drop = FALSE])
    storage.mode(m) <- "double"
    p <- predict(models[[key]], m)
    if (is.null(dim(p))) p <- matrix(p, ncol = length(CLASS_LEVELS), byrow = TRUE)
    colnames(p) <- CLASS_LEVELS
  }
  p[, CLASS_LEVELS, drop = FALSE]
}

# ---------------------------------------------------------------------------
# 3. The decision
# ---------------------------------------------------------------------------

# Binary framing: GO if P(go) >= threshold, otherwise don't go. If not going,
# also report which kick the model thinks is more likely.
make_decision <- function(p, threshold = 0.5) {
  go <- unname(p["go"] >= threshold)
  kick <- if (p["field_goal"] >= p["punt"]) "field_goal" else "punt"
  strength <- if (abs(p["go"] - threshold) >= 0.25) "Clear call"
              else if (abs(p["go"] - threshold) >= 0.10) "Leaning"
              else "Toss-up"
  list(go = go, kick = kick, strength = strength)
}

# ---------------------------------------------------------------------------
# 4. Explanation, part 1: which factors push the call?
# ---------------------------------------------------------------------------

# For each factor group, replace the group's values with those of many "typical"
# fourth downs (the background sample), and average the model's P(go).
# effect = P(go | your situation) - P(go | that factor made typical).
# Positive effect = this factor pushes toward going.
explain_effects <- function(models, key, situation, background, class = "go") {
  p_user <- predict_probs(models, key, situation)[1, class]
  effects <- vapply(names(FACTOR_GROUPS), function(g) {
    cols <- FACTOR_GROUPS[[g]]
    mod <- situation[rep(1, nrow(background)), , drop = FALSE]
    mod[, cols] <- background[, cols]
    mod$ydstogo <- pmin(mod$ydstogo, mod$yardline_100)   # no impossible 4th-and-20 at the 3
    p_user - mean(predict_probs(models, key, mod)[, class])
  }, numeric(1))
  out <- data.frame(group = names(effects), effect = unname(effects), stringsAsFactors = FALSE)
  out[order(-abs(out$effect)), ]
}

typical_go_rate <- function(models, key, background) {
  mean(predict_probs(models, key, background)[, "go"])
}

# ---------------------------------------------------------------------------
# 5. Explanation, part 2: what did coaches actually do in similar spots?
# ---------------------------------------------------------------------------

# Nearest historical fourth downs. Distances are scaled so that
# 1 yard-to-go, 8 yards of field, 7 points, 10 minutes, 10 mph of wind each count as "one unit".
find_similar <- function(history, situation, k = 60, seasons = unique(history$season)) {
  h <- history[history$season %in% seasons, ]
  if (nrow(h) == 0) return(h)
  scale <- c(ydstogo = 1, yardline_100 = 8, score_differential = 7, game_seconds_remaining = 600, wind = 10)
  d2 <- rep(0, nrow(h))
  for (v in names(scale)) d2 <- d2 + ((h[[v]] - situation[[v]]) / scale[[v]])^2
  h[order(d2)[seq_len(min(k, nrow(h)))], ]
}

summarise_similar <- function(sim) {
  go <- sim[sim$choice == "go", ]
  conv <- sum(go$fourth_down_converted == 1, na.rm = TRUE)
  fail <- sum(go$fourth_down_failed == 1, na.rm = TRUE)
  data.frame(
    plays      = nrow(sim),
    go         = if (nrow(sim)) mean(sim$choice == "go") else NA_real_,
    punt       = if (nrow(sim)) mean(sim$choice == "punt") else NA_real_,
    field_goal = if (nrow(sim)) mean(sim$choice == "field_goal") else NA_real_,
    attempts   = conv + fail,
    conv_rate  = if (conv + fail > 0) conv / (conv + fail) else NA_real_
  )
}

ERAS <- function(history) {
  list("1999-2017" = 1999:2017, "2018-2021" = 2018:2021,
       "2022-2025" = 2022:max(history$season))
}

similar_by_era <- function(history, situation, k = 60) {
  eras <- ERAS(history)
  rows <- lapply(names(eras), function(e) {
    cbind(era = e, summarise_similar(find_similar(history, situation, k, eras[[e]])))
  })
  do.call(rbind, rows)
}

# ---------------------------------------------------------------------------
# 6. Explanation, part 3: plain-English sentences
# ---------------------------------------------------------------------------

pct <- function(x) paste0(round(100 * x), "%")

field_pos_label <- function(y) {
  if (y == 50) "midfield" else if (y > 50) paste0("your own ", 100 - y) else paste0("the opponent's ", y)
}

clock_label <- function(sit) {
  qtr <- sit$qtr
  q_secs <- if (qtr <= 4) sit$game_seconds_remaining - (4 - qtr) * 900 else sit$game_seconds_remaining
  sprintf("%s, %d:%02d left", if (qtr <= 4) paste0("Q", qtr) else "OT",
          as.integer(q_secs %/% 60), as.integer(round(q_secs %% 60)))
}

score_label <- function(d) {
  if (d > 0) paste0("leading by ", d) else if (d < 0) paste0("trailing by ", abs(d)) else "tied"
}

group_phrase <- function(group, sit) {
  switch(group,
    distance       = sprintf("4th-and-%d", sit$ydstogo),
    field_position = sprintf("Having the ball at %s (a %d-yard field goal try)",
                             field_pos_label(sit$yardline_100), sit$yardline_100 + 17),
    score          = paste0("Being ", score_label(sit$score_differential)),
    clock          = paste0("The clock (", clock_label(sit), ")"),
    timeouts       = sprintf("The timeout situation (%d yours, %d theirs)",
                             sit$posteam_timeouts_remaining, sit$defteam_timeouts_remaining),
    context        = sprintf("Playing %s as a %s", if (sit$home == 1) "at home" else "on the road",
                             if (sit$spread_pos > 0) paste0(sit$spread_pos, "-point favorite")
                             else if (sit$spread_pos < 0) paste0(abs(sit$spread_pos), "-point underdog")
                             else "pick'em"),
    weather        = if (sit$wind < 1) "No wind (or indoors)" else sprintf("A %d mph wind", round(sit$wind)))
}

# Returns a character vector of bullet points.
build_explanation <- function(sit, p, effects, typical, era_tbl, min_effect = 0.01, max_items = 4) {
  out <- character(0)

  out <- c(out, sprintf(
    "The model puts the chance a coach goes for it at %s (punt %s, field goal %s). A typical recent 4th down is about %s.",
    pct(p[["go"]]), pct(p[["punt"]]), pct(p[["field_goal"]]), pct(typical)))

  big <- effects[abs(effects$effect) >= min_effect, ]
  big <- head(big, max_items)
  if (nrow(big) == 0) {
    out <- c(out, "No single factor stands out; this looks like a fairly ordinary fourth down.")
  } else {
    for (i in seq_len(nrow(big))) {
      out <- c(out, sprintf("%s %s the chance of going for it by about %d point%s compared with a typical 4th down.",
                            group_phrase(big$group[i], sit),
                            if (big$effect[i] > 0) "raises" else "lowers",
                            round(abs(100 * big$effect[i])),
                            if (round(abs(100 * big$effect[i])) == 1) "" else "s"))
    }
  }

  recent <- era_tbl[era_tbl$era == tail(era_tbl$era, 1), ]
  oldest <- era_tbl[era_tbl$era == era_tbl$era[1], ]
  if (recent$plays >= 20) {
    msg <- sprintf("Among the %d most similar fourth downs from %s, coaches went for it %s of the time",
                   recent$plays, recent$era, pct(recent$go))
    if (!is.na(recent$conv_rate) && recent$attempts >= 5)
      msg <- paste0(msg, sprintf(" and converted %s of those tries (%d attempts)", pct(recent$conv_rate), recent$attempts))
    if (oldest$plays >= 20)
      msg <- paste0(msg, sprintf(", versus %s in %s", pct(oldest$go), oldest$era))
    out <- c(out, paste0(msg, "."))
  }
  out
}

# ---------------------------------------------------------------------------
# 7. What-if curve
# ---------------------------------------------------------------------------

what_if_curve <- function(models, key, sit, var) {
  vals <- switch(var,
    ydstogo            = seq_len(min(20, max(1, sit$yardline_100))),
    yardline_100       = 1:99,
    score_differential = -28:28)
  grid <- sit[rep(1, length(vals)), , drop = FALSE]
  grid[[var]] <- vals
  grid$ydstogo <- pmin(grid$ydstogo, grid$yardline_100)
  p <- predict_probs(models, key, grid)
  data.frame(x = rep(vals, 3),
             choice = rep(CLASS_LEVELS, each = length(vals)),
             prob = as.vector(p[, CLASS_LEVELS]))
}

