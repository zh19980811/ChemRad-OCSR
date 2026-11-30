# Run from the repository root with Rscript docs/figures/plot_benchmarks.R
library(grid)

out <- "docs/figures"
general <- read.csv(file.path(out, "general10.csv"))
radio <- read.csv(file.path(out, "combined3704.csv"))
stopifnot(ncol(general) == 11, nrow(general) == 8, nrow(radio) == 8,
          setequal(general$model, radio$model), all(radio$total == 3704),
          all(general[-1] >= 0 & general[-1] <= 100),
          all(radio$correct >= 0 & radio$correct <= radio$total))

draw <- function(models, exact, title, subtitle, accuracy_format) {
  order_by_score <- order(exact, decreasing = TRUE)
  models <- models[order_by_score]
  exact <- exact[order_by_score]
  ink <- "#22333E"
  accent <- "#9A345F"
  label <- function(text, x, y, size, color = ink, bold = FALSE, just = "left") {
    grid.text(text, x, y, just = just, gp = gpar(fontfamily = "sans", fontsize = size,
              col = color, fontface = if (bold) "bold" else "plain"))
  }
  grid.newpage()
  label(title, .025, .935, 18, bold = TRUE)
  label(subtitle, .025, .845, 10.5)
  pushViewport(viewport(x = .29, y = .15, width = .67, height = .61,
                        just = c("left", "bottom"), xscale = c(0, 100),
                        yscale = c(.5, length(models) + .5)))
  for (tick in seq(0, 100, 25)) {
    x <- unit(tick, "native")
    grid.lines(unit.c(x, x), unit(c(0, 1), "npc"),
               gp = gpar(col = if (tick == 0) "#94A1AC" else "#E1E7EA", lwd = .65))
    label(tick, x, unit(-2.6, "mm"), 8.5, "#52636F", just = c("center", "top"))
  }
  for (i in seq_along(models)) {
    y <- unit(length(models) + 1 - i, "native")
    ours <- models[i] == "ChemRad-OCSR"
    label(models[i], unit(-2, "mm"), y, 9.4, if (ours) accent else ink, ours, "right")
    grid.rect(unit(0, "native"), y, width = unit(exact[i], "native"),
              height = unit(.56, "native"), just = c("left", "center"),
              gp = gpar(fill = if (ours) accent else "#94ACBD", col = NA))
    label(sprintf(accuracy_format, exact[i]), unit(exact[i], "native") + unit(1.5,"mm"),
          y, 9.4, if (ours) accent else ink, ours)
  }
  popViewport()
  label("Canonical exact match (%)", .625, .019, 9, just = "center")
}

export_plot <- function(stem, ...) {
  png(file.path(out, paste0(stem, ".png")), width = 5.2, height = 3.35,
      units = "in", res = 200, type = "cairo", bg = "white")
  draw(...)
  invisible(dev.off())
  pdf(file.path(out, paste0(stem, ".pdf")), width = 5.2, height = 3.35,
      family = "Helvetica", bg = "white", useDingbats = FALSE)
  draw(...)
  invisible(dev.off())
}

export_plot("general10", general$model, rowMeans(general[-1]), "General OCSR",
            "Equal-weight mean across 10 datasets", "%.1f")
export_plot("combined3704", radio$model, 100 * radio$correct / radio$total,
            "Radiochemistry", "Combined set of 3,704 unique structures", "%.2f")
