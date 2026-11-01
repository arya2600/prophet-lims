package ie.ncirl.lims;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;

/** One laboratory sample with the number of tests ordered on it. */
public record SampleRequest(@Min(1) @Max(100) int testCount) {}