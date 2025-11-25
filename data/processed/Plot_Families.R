# Load necessary libraries
library(ggplot2)
library(readr)
# path to file from projects root-directory
png(file = "data/processed/time_until_peck_by_family.png")
# Load data
# path to the .csv (the one with the "Observation date" column
df <- read_csv("data/processed/Data_until_21.csv")
names(df)[names(df) == "Duration (s)"] <- "Duration"

# Define groups
group_a <- c("Pica pica", "Corvus corone")
group_b <- c("Parus major", "Cyanistes caeruleus")

# Create Group column
df$Group <- NA # Start with NA
df$Group[df$Subject %in% group_a] <- "Corvidae (Rabenvögel)"
df$Group[df$Subject %in% group_b] <- "Paridae (Meisen)"

# Basic boxplot
boxplot(Duration ~ Group,
        data = df,
        col = c("#BEBEBE", "#ADD8E6"), # pastel colors c("#444444", "#BEBEBE", "#FFFACD", "#ADD8E6")
        border = "gray30",
        main = "Larger vs Smaller Birds",
        xlab = "Bird Group",
        ylab = "Time from landing until peck (s)",
        outline = FALSE
) # Hide outlier dots (like outlier.shape = NA)
dev.off()
