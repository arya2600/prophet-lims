package ie.ncirl.lims;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Size;
import java.util.List;

/** A scheduled batch: many samples submitted together. */
public record BatchRequest(@NotEmpty @Size(max = 2000) List<@Valid SampleRequest> samples) {}