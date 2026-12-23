# Run from the repository root with Rscript docs/figures/plot_followup.R
library(grid)
folder <- "docs/figures"
read_counts <- function(stem) read.csv(file.path(folder, paste0(stem, ".csv")), check.names = FALSE)
g <- read_counts("general10_counts")
r <- read_counts("combined3704_followup")
s <- read_counts("combined3704_sources")
a <- read_counts("comparison17")
totals <- as.numeric(g[1, -1])
counts <- as.matrix(g[-1, -1])
general <- a[a$group == "general", ]
stopifnot(g$model[1] == "Total", ncol(counts) == 10, all(totals > 0),
          !anyDuplicated(g$model), !anyDuplicated(r$model), setequal(g$model[-1], r$model),
          all(r$total == 3704), all(r$correct >= 0 & r$correct <= r$total),
          sum(s$retained) == 3704, all(s$chemrad_original + s$fit640_fixed - s$fit640_lost == s$fit640_correct),
          nrow(a) == 17, sum(a$n) == 61281, !anyDuplicated(a$dataset),
          identical(colnames(counts), general$dataset), all(totals == general$n))
rates <- sweep(counts, 2, totals, "/")
stopifnot(all(rates >= 0 & rates <= 1))
for (key in c("chemrad_original", "fit640", "como_post")) {
  name <- switch(key, chemrad_original = "ChemRad-OCSR (original)",
                 fit640 = "ChemRad-OCSR (640 px)", como_post = "COMO (full)")
  stopifnot(sum(g$model == name) == 1, all(counts[g$model[-1] == name, ] == general[[key]]))
  column <- if (key == "fit640") "fit640_correct" else key
  stopifnot(sum(s[[column]]) == r$correct[r$model == name])
}
# Print the README table from exact counts, using one vote per dataset.
macro <- function(rows) colMeans(100 * a[rows, -(1:3)] / a$n[rows])
print(round(cbind(sapply(c("general", "specialist", "long"), function(x) macro(a$group == x)),
                  all17 = macro(seq_len(nrow(a)))), 2))

plot_ranking <- function(stem, title, subtitle, models, scores) {
  idx <- order(scores, decreasing = TRUE)
  models <- models[idx]
  scores <- scores[idx]
  ink <- "#1B303F"
  colors <- c("ChemRad-OCSR (640 px)" = "#A52A55", "ChemRad-OCSR (original)" = "#17736C",
              "COMO (full)" = "#3F5791")
  draw <- function() {
    grid.newpage()
    label <- function(value, x, y, size, col = ink, face = "plain", just = "left") {
      grid.text(value, x, y, just = just, gp = gpar(fontsize = size, col = col, fontface = face))
    }
    label(title, .025, .935, 18, face = "bold")
    label(subtitle, .025, .852, 11, "#425565")
    left <- .357
    width <- .505
    pos <- function(score) left + width * score / 100
    for (tick in seq(0, 100, 25)) {
      grid.lines(c(pos(tick), pos(tick)), c(.095, .79),
                 gp = gpar(col = if (tick == 0) "#AAB9C4" else "#E0E6EB", lwd = .8))
      label(tick, pos(tick), .053, 9, "#465D6E", just = "center")
    }
    step <- .695 / length(models)
    for (i in seq_along(models)) {
      model <- models[i]
      y <- .79 - (i - .5) * step
      special <- model %in% names(colors)
      color <- if (special) colors[[model]] else ink
      face <- if (special) "bold" else "plain"
      label(model, left - .016, y, 10.8, color, face, "right")
      grid.rect(left, y, width = width * scores[i] / 100, height = step * .55,
                just = c("left", "center"), gp = gpar(fill = if (special) color else "#9CB2C2", col = NA))
      label(sprintf("%.2f", scores[i]), .973, y, 11, color, face, "right")
    }
  }
  png(file.path(folder, paste0(stem, ".png")), width = 6, height = 4.2,
      units = "in", res = 200, type = "cairo", bg = "white")
  draw()
  invisible(dev.off())
  pdf(file.path(folder, paste0(stem, ".pdf")), width = 6, height = 4.2,
      family = "Helvetica", bg = "white", useDingbats = FALSE)
  draw()
  invisible(dev.off())
}

plot_ranking("general10_followup", "General OCSR", "Canonical exact match (%) across 10 equally weighted datasets",
             g$model[-1], 100 * rowMeans(rates))
plot_ranking("combined3704_followup", "Radiochemistry and long SMILES", "Canonical exact match (%) on 3,704 unique structures",
             r$model, 100 * r$correct / r$total)
