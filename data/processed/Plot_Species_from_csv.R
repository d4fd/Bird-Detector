library(readr)

input_path <- "data/processed/Data_until_21.csv"
if (!file.exists(input_path)) stop("Input file not found: ", input_path)
out_file <- "data/processed/time_until_peck_by_species.png"

df <- read_csv(input_path, show_col_types = FALSE)

# Normalize duration column name if necessary
if ("Duration (s)" %in% names(df)) {
     df$Duration <- df[["Duration (s)"]]
} else if (!("Duration" %in% names(df))) {
     stop("No Duration column found in the data.")
}

# Ensure Subject column exists
if (!("Subject" %in% names(df))) stop("No Subject column found in the data.")

y <- df$Duration
x <- df$Subject

ordered_species <- factor(x, levels = c("Corvus corone", "Pica pica", "Parus major", "Cyanistes caeruleus"))

# Colors (one per level)
cols <- c("#444444", "#BEBEBE", "#FFFACD", "#ADD8E6")
cols <- cols[seq_len(nlevels(ordered_species))]

dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
png(filename = out_file, width = 800, height = 600)

# Draw boxplots by ordered species
boxplot(y ~ ordered_species,
     outline = FALSE,
     cex.axis = 0.9,
     col = cols,
     xlab = "Species",
     ylab = "Time from landing until peck (s)",
     main = ""
)

dev.off()
