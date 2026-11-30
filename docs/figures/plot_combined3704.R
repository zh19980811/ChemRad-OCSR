# From the repository root: Rscript docs/figures/plot_combined3704.R
library(grid)

out <- "docs/figures"
scores <- read.csv(file.path(out, "combined3704.csv"))
stopifnot(nrow(scores) == 8, all(scores$total == 3704),
          all(scores$correct >= 0 & scores$correct <= scores$total))
scores <- scores[order(scores$correct, decreasing = TRUE), ]
exact <- 100 * scores$correct / scores$total
ink <- "#22333E"
accent <- "#9A345F"

draw <- function() {
  grid.newpage()
  label <- function(text, x, y, size, color = ink, bold = FALSE, just = "centre") {
    grid.text(text, x, y, just = just,
              gp = gpar(fontfamily = "sans", fontsize = size, col = color,
                        fontface = if (bold) "bold" else "plain"))
  }
  label("Radiochemistry structure recognition", .068, .924, 21, bold = TRUE, just = "left")
  label("Combined evaluation set   /   3,704 unique structures", .068, .840, 12,
        "#465B68", just = "left")
  label("Canonical exact match (%)", .068, .714, 10, just = "left")
  pushViewport(viewport(x = .068, y = .168, width = .913, height = .495,
                        just = c("left", "bottom"), xscale = c(.5, 8.5),
                        yscale = c(0, 80), clip = "off"))
  ticks <- seq(0, 80, 20)
  for (tick in ticks) {
    yy <- unit(tick, "native")
    grid.lines(unit(c(0, 1), "npc"), unit.c(yy, yy),
               gp = gpar(col = if (tick == 0) "#84939C" else "#DFE5E9", lwd = .7))
    label(tick, unit(-.013, "npc"), yy, 9, "#52636F", just = "right")
  }
  for (i in seq_len(nrow(scores))) {
    x <- unit(i, "native")
    own <- scores$model[i] == "ChemRad-OCSR"
    grid.rect(x, unit(0, "native"), width = unit(.64, "native"),
              height = unit(exact[i], "native"), just = c("center", "bottom"),
              gp = gpar(fill = if (own) accent else "#94ACBD", col = NA))
    label(sprintf("%.2f", exact[i]), x, unit(exact[i], "native") + unit(2.6, "mm"),
          11, if (own) accent else ink, own, just = "bottom")
    name <- sub(" \\(local\\)$", "\n(local)", scores$model[i])
    label(name, x, unit(-3, "mm"), 10, if (own) accent else ink, own, just = "top")
  }
  popViewport()
}

png(file.path(out, "combined3704.png"), width = 10.5, height = 4.5,
    units = "in", res = 180, type = "cairo", bg = "white")
draw()
invisible(dev.off())
pdf(file.path(out, "combined3704.pdf"), width = 10.5, height = 4.5,
    family = "Helvetica", bg = "white", useDingbats = FALSE)
draw()
invisible(dev.off())
