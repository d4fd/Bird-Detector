# Load necessary libraries
library(ggplot2)
library(readr)

# Input file
input_path <- "data/processed/Data_until_21.csv"
if (!file.exists(input_path)) stop("Input file not found: ", input_path)

# Create output file path
output_path <- "data/processed/test_results.txt"
dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)

# Load data
df <- read_csv(input_path, show_col_types = FALSE)
if ("Duration (s)" %in% names(df)) names(df)[names(df) == "Duration (s)"] <- "Duration"

# Define families
family_a <- c("Pica pica", "Corvus corone")
family_b <- c("Parus major", "Cyanistes caeruleus")

# Create Family column
df$Family <- NA_character_
df$Family[df$Subject %in% family_a] <- "Corvidae (Rabenvögel)"
df$Family[df$Subject %in% family_b] <- "Paridae (Meisen)"

# Clean missing data
df_clean <- subset(df, !is.na(Family) & !is.na(Duration))
if (nrow(df_clean) == 0) stop("No data after cleaning. Check Subject and Duration columns.")

# --- Tests ---
# Welch two-sample t-test
t_test_result <- t.test(Duration ~ Family, data = df_clean)

# Wilcoxon rank-sum test (non-parametric)
wilcox_result <- wilcox.test(Duration ~ Family, data = df_clean, exact = FALSE)

# Descriptives by Family
summary_corvidae <- summary(df_clean$Duration[df_clean$Family == "Corvidae (Rabenvögel)"])
summary_paridae <- summary(df_clean$Duration[df_clean$Family == "Paridae (Meisen)"])
sd_corvidae <- sd(df_clean$Duration[df_clean$Family == "Corvidae (Rabenvögel)"], na.rm = TRUE)
sd_paridae <- sd(df_clean$Duration[df_clean$Family == "Paridae (Meisen)"], na.rm = TRUE)
n_corvidae <- sum(df_clean$Family == "Corvidae (Rabenvögel)")
n_paridae <- sum(df_clean$Family == "Paridae (Meisen)")

# Write results to file
sink(output_path)
cat("Time until first peck: Family comparison\n")
cat("Input:", input_path, "\n")
cat("N Corvidae:", n_corvidae, " | N Paridae:", n_paridae, "\n\n")

cat("=== Welch Two Sample t-test ===\n")
print(t_test_result)

cat("\n=== Wilcoxon Rank-Sum Test (Mann–Whitney U) ===\n")
print(wilcox_result)

cat("\n--- Summary Statistics ---\n")
cat("\nCorvidae (Rabenvögel):\n")
print(summary_corvidae)
cat("Standard deviation:", sd_corvidae, "\n\n")

cat("Paridae (Meisen):\n")
print(summary_paridae)
cat("Standard deviation:", sd_paridae, "\n")
sink()

# Also print to console
print(t_test_result)
print(wilcox_result)
cat("\nCorvidae (Rabenvögel) summary and SD:\n")
print(summary_corvidae)
cat("SD:", sd_corvidae, "\n")
cat("\nParidae (Meisen) summary and SD:\n")
print(summary_paridae)
cat("SD:", sd_paridae, "\n")

cat(paste0("Results written to: ", output_path, "\n"))
