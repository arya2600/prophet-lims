package ie.ncirl.lims;

import jakarta.validation.Valid;
import java.util.Map;
import java.util.UUID;
import org.springframework.web.bind.annotation.*;

@RestController
public class LabController {

    private final LabProcessor lab;

    public LabController(LabProcessor lab) {
        this.lab = lab;
    }

    /** Submit one sample; it is processed and the result returned. */
    @PostMapping("/samples")
    public Map<String, Object> submitSample(@Valid @RequestBody SampleRequest req) {
        long start = System.nanoTime();
        String id = UUID.randomUUID().toString();
        String result = lab.processTests(id, req.testCount());
        return Map.of("sampleId", id, "testCount", req.testCount(), "status", "COMPLETED",
                "resultHash", result, "processingMs", (System.nanoTime() - start) / 1_000_000);
    }

    /** Retrieve a result (lightweight). */
    @GetMapping("/results/{sampleId}")
    public Map<String, Object> getResult(@PathVariable String sampleId,
                                         @RequestParam(defaultValue = "9") int tests) {
        int t = Math.min(Math.max(tests, 1), 100);
        long start = System.nanoTime();
        String result = lab.retrieve(sampleId, t);
        return Map.of("sampleId", sampleId, "testCount", t, "resultHash", result,
                "processingMs", (System.nanoTime() - start) / 1_000_000);
    }

    /** Submit a scheduled batch of samples in one request. */
    @PostMapping("/batches")
    public Map<String, Object> submitBatch(@Valid @RequestBody BatchRequest req) {
        long start = System.nanoTime();
        int totalTests = 0;
        for (SampleRequest s : req.samples()) {
            lab.processTests(UUID.randomUUID().toString(), s.testCount());
            totalTests += s.testCount();
        }
        return Map.of("batchId", UUID.randomUUID().toString(), "samples", req.samples().size(),
                "totalTests", totalTests, "status", "COMPLETED",
                "processingMs", (System.nanoTime() - start) / 1_000_000);
    }
}