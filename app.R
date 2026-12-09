# app.R: 4th Down Decision Simulator
# Run train_models.R once first, then:  shiny::runApp()

library(shiny)
library(ggplot2)
library(xgboost)
library(nnet)
library(splines)

source("helpers.R")

if (!file.exists("model/meta.rds")) {
  stop("Model files not found. Run train_models.R once first (it creates the ./model folder).")
}

# ---- Load saved artifacts --------------------------------------------------
meta    <- readRDS("model/meta.rds")
history <- readRDS("model/history.rds")
drift   <- readRDS("model/drift.rds")
models  <- list(
  gbm        = xgb.load("model/gbm.ubj"),
  gbm_recent = xgb.load("model/gbm_recent.ubj"),
  logit      = readRDS("model/logit.rds")
)

# Guard: the saved files must have been created with the same feature list as helpers.R
stale <- !setequal(meta$features, FEATURES) || length(setdiff(FEATURES, names(history))) > 0
if (stale) {
  stop("The files in ./model were built with a different feature set than helpers.R ",
       "(missing: ", paste(setdiff(FEATURES, names(history)), collapse = ", "), "). ",
       "Re-run train_models.R to rebuild them, then restart the app.")
}

# "Typical recent 4th down" sample used as the reference point for explanations
set.seed(1)
recent_hist <- history[history$season >= 2022, ]
background  <- recent_hist[sample(nrow(recent_hist), min(400, nrow(recent_hist))), FEATURES]

model_choices <- c(
  "Gradient boosting, trained 1999-2021 (report model)"       = "gbm",
  "Gradient boosting, trained 2018-2023 (recent behavior)"    = "gbm_recent",
  "Multinomial logistic, trained 1999-2021"                   = "logit"
)

choice_labels <- c(field_goal = "Field goal", go = "Go for it", punt = "Punt")
choice_colors <- c("Field goal" = "#8e6bbf", "Go for it" = "#2a78d6", "Punt" = "#9aa5b1")

# ---- UI --------------------------------------------------------------------
ui <- fluidPage(
  theme = bslib::bs_theme(version = 5, bootswatch = "flatly"),
  titlePanel("4th Down Decision Simulator"),
  sidebarLayout(
    sidebarPanel(
      width = 4,
      h5("Game situation (you have the ball, 4th down)"),
      selectInput("qtr", "Quarter",
                  c("1st" = 1, "2nd" = 2, "3rd" = 3, "4th" = 4, "Overtime" = 5), selected = 3),
      fluidRow(
        column(6, numericInput("mins", "Minutes left", 3, min = 0, max = 15, step = 1)),
        column(6, numericInput("secs", "Seconds", 45, min = 0, max = 59, step = 1))
      ),
      numericInput("ydstogo", "Yards to go", 2, min = 1, max = 40, step = 1),
      fluidRow(
        column(7, radioButtons("side", "Ball is on", c("Opponent's side" = "opp", "Your side" = "own"))),
        column(5, numericInput("yard", "Yard line", 40, min = 1, max = 50, step = 1))
      ),
      sliderInput("margin", "Score margin (your team minus opponent)", min = -30, max = 30, value = 10, step = 1),
      fluidRow(
        column(6, selectInput("to_off", "Your timeouts", 0:3, selected = 3)),
        column(6, selectInput("to_def", "Their timeouts", 0:3, selected = 3))
      ),
      radioButtons("home", "Playing", c("At home" = 1, "On the road" = 0), inline = TRUE),
      numericInput("spread", "Point spread (+ means your team is favored)", 0, min = -25, max = 25, step = 0.5),
      numericInput("wind", "Wind (mph; 0 if none or indoors)", 0, min = 0, max = 50, step = 1),
      hr(),
      selectInput("model", "Model", model_choices),
      sliderInput("threshold", "Say GO when the chance of going is at least",
                  min = 0.2, max = 0.8, value = 0.5, step = 0.05)
    ),
    mainPanel(
      width = 8,
      tabsetPanel(
        tabPanel("The call",
                 br(),
                 uiOutput("decision"),
                 br(),
                 fluidRow(
                   column(6, plotOutput("prob_plot", height = 260)),
                   column(6, plotOutput("driver_plot", height = 260))
                 ),
                 h4("Why?"),
                 uiOutput("why"),
                 h4("What coaches actually did in the most similar situations"),
                 tableOutput("similar"),
                 p(class = "text-muted small",
                   "Similar = closest historical fourth downs by yards to go, field position, score margin, time left and wind (up to 60 per era).")
        ),
        tabPanel("What-if",
                 br(),
                 selectInput("whatif_var", "Change this and keep everything else the same:",
                             c("Yards to go" = "ydstogo", "Field position (yards from opponent end zone)" = "yardline_100",
                               "Score margin" = "score_differential")),
                 plotOutput("whatif_plot", height = 380),
                 p(class = "text-muted small", "The dashed line marks your current situation.")
        ),
        tabPanel("Model & evidence",
                 br(),
                 h4("How the models did on held-out seasons (2024-2025)"),
                 tableOutput("metrics"),
                 p(class = "text-muted small",
                   "Lower log loss and Brier are better. Models were trained on earlier seasons, tuned on 2022-2023, and never saw 2024-2025."),
                 h4("Have coaches changed?"),
                 plotOutput("drift_plot", height = 340),
                 h4("Read this before trusting a call"),
                 tags$ul(
                   tags$li("The model predicts what NFL coaches usually do in a situation. It does not compute win probability, so it is not proof that going for it is the best decision."),
                   tags$li("Coaches have become more aggressive over time, so the model trained on 1999-2021 tends to under-predict going for it. The 2018-2023 model is the report's suggested fix."),
                   tags$li("It only sees eleven situation features (distance, field position, score, clock, timeouts, home/away, spread, wind). It does not know the opponent, other weather such as rain or cold, injuries or the quality of your kicker. Wind of 0 covers both calm outdoor games and domes, because the data does not separate them.")
                 )
        )
      )
    )
  )
)

# ---- Server ----------------------------------------------------------------
server <- function(input, output, session) {
  sit <- reactive({
    req(input$mins, input$secs, input$ydstogo, input$yard, input$spread, input$wind)
    qtr  <- as.numeric(input$qtr)
    mins <- input$mins
    secs <- input$secs
    max_secs <- if (qtr == 5) 600 else 900
    validate(
      need(mins >= 0 && secs >= 0 && secs <= 59, "Enter a valid clock time."),
      need(mins * 60 + secs <= max_secs,
           paste0("A ", if (qtr == 5) "10" else "15", "-minute period can't have more than ",
                  max_secs / 60, ":00 left."))
    )
    s <- build_situation(qtr, mins, secs, input$ydstogo, input$side, input$yard,
                         input$margin, as.numeric(input$to_off), as.numeric(input$to_def),
                         as.numeric(input$home), input$spread, input$wind)
    validate(need(s$ydstogo <= s$yardline_100,
                  "Yards to go can't be more than the distance to the end zone."))
    s
  })
  
  probs    <- reactive(predict_probs(models, input$model, sit())[1, ])
  decision <- reactive(make_decision(probs(), input$threshold))
  effects  <- reactive(explain_effects(models, input$model, sit(), background))
  typical  <- reactive(typical_go_rate(models, input$model, background))
  eras_tbl <- reactive(similar_by_era(history, sit(), k = 60))
  
  output$decision <- renderUI({
    p <- probs(); d <- decision(); s <- sit()
    if (d$go) {
      title <- "GO FOR IT"; cls <- "bg-success"
      sub <- sprintf("%s: the model gives a %s chance a coach goes for it here.", d$strength, pct(p[["go"]]))
    } else {
      kick <- if (d$kick == "punt") "Punt" else sprintf("Kick the field goal (%d yards)", s$yardline_100 + 17)
      title <- "DON'T GO FOR IT"; cls <- "bg-danger"
      sub <- sprintf("%s: only a %s chance of going. Most likely alternative: %s (%s).",
                     d$strength, pct(p[["go"]]), tolower(kick),
                     pct(p[[d$kick]]))
    }
    div(class = paste("p-4 rounded text-white", cls),
        h2(title, class = "mb-1"),
        p(sub, class = "mb-0 fs-5"))
  })
  
  output$prob_plot <- renderPlot({
    p <- probs()
    df <- data.frame(choice = choice_labels[CLASS_LEVELS], prob = as.numeric(p[CLASS_LEVELS]))
    ggplot(df, aes(choice, prob, fill = choice)) +
      geom_col(width = 0.6, show.legend = FALSE) +
      geom_text(aes(label = pct(prob)), vjust = -0.4, size = 5) +
      scale_fill_manual(values = choice_colors) +
      scale_y_continuous(limits = c(0, 1.05), labels = function(x) paste0(100 * x, "%")) +
      labs(title = "What the model expects a coach to do", x = NULL, y = NULL) +
      theme_minimal(base_size = 13) + theme(panel.grid.major.x = element_blank())
  })
  
  output$driver_plot <- renderPlot({
    e <- effects()
    labels <- c(distance = "Yards to go", field_position = "Field position", score = "Score margin",
                clock = "Clock", timeouts = "Timeouts", context = "Home/away & spread", weather = "Wind")
    e$label <- factor(labels[e$group], levels = rev(labels[e$group]))
    ggplot(e, aes(100 * effect, label, fill = effect > 0)) +
      geom_col(width = 0.6, show.legend = FALSE) +
      geom_vline(xintercept = 0, color = "grey40") +
      scale_fill_manual(values = c(`TRUE` = "#2a78d6", `FALSE` = "#d9534f")) +
      labs(title = "What pushes toward / away from going",
           x = "Change in chance of going (percentage points)", y = NULL) +
      theme_minimal(base_size = 13)
  })
  
  output$why <- renderUI({
    items <- build_explanation(sit(), probs(), effects(), typical(), eras_tbl())
    tags$ul(lapply(items, tags$li))
  })
  
  output$similar <- renderTable({
    t <- eras_tbl()
    data.frame(
      Era = t$era,
      `Similar plays` = t$plays,
      `Went for it` = pct(t$go),
      Punted = pct(t$punt),
      `Field goal` = pct(t$field_goal),
      `Conversion rate when going` = ifelse(is.na(t$conv_rate) | t$attempts < 5, "n/a (too few)",
                                            paste0(pct(t$conv_rate), " (", t$attempts, " tries)")),
      check.names = FALSE)
  }, striped = TRUE)
  
  output$whatif_plot <- renderPlot({
    s <- sit()
    curve <- what_if_curve(models, input$model, s, input$whatif_var)
    curve$label <- choice_labels[curve$choice]
    xlab <- c(ydstogo = "Yards to go", yardline_100 = "Yards from opponent's end zone",
              score_differential = "Score margin (your team minus opponent)")[[input$whatif_var]]
    ggplot(curve, aes(x, prob, color = label)) +
      geom_line(linewidth = 1.2) +
      geom_vline(xintercept = s[[input$whatif_var]], linetype = "dashed", color = "grey40") +
      scale_color_manual(values = choice_colors) +
      scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%")) +
      labs(x = xlab, y = "Chance a coach picks it", color = NULL) +
      theme_minimal(base_size = 13) + theme(legend.position = "top")
  })
  
  output$metrics <- renderTable({
    r <- meta$test_results
    names(r) <- c("Model", "Log loss", "Brier", "Accuracy", "Macro F1", "Go recall")
    r
  }, digits = 3, striped = TRUE)
  
  output$drift_plot <- renderPlot({
    ggplot(drift, aes(season, 100 * rate, color = series)) +
      geom_line(linewidth = 1) + geom_point(size = 1.8) +
      scale_color_manual(values = c("Actual" = "#2a78d6", "Model trained 1999-2021" = "#eb6834",
                                    "Model trained 2018-2023" = "#2e9e6b")) +
      labs(x = NULL, y = "Fourth downs where team went for it (%)", color = NULL,
           title = "Actual go-for-it rate vs. what each model expects") +
      theme_minimal(base_size = 13) + theme(legend.position = "top")
  })
}

shinyApp(ui, server)