palette <- data.frame(
  name = c("Amber", "Gold", "Champagne", "Ember", "Ribbon", "Star"),
  r = rep(1, 6),
  g = c(.32, .56, .79, .39, .70, .80),
  b = c(.045, .10, .36, .11, .27, .43),
  strength = c(3.4, 6.0, 10.0, 2.4, 8.0, 13.0)
)
write.table(palette, "palette.csv", sep = ",", quote = FALSE, row.names = FALSE)
