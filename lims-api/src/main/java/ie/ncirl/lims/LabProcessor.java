package ie.ncirl.lims;

import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

@Service
public class LabProcessor {

    private final int workPerTest;
    private final Counter testsProcessed;

    public LabProcessor(@Value("${lims.work-per-test:2000}") int workPerTest, MeterRegistry registry) {
        this.workPerTest = workPerTest;
        this.testsProcessed = Counter.builder("lims.tests.processed")
                .description("Number of laboratory tests processed")
                .register(registry);
    }

    /** Full processing of a sample: CPU cost grows with the number of tests. */
    public String processTests(String sampleId, int tests) {
        String hash = work(sampleId, tests, workPerTest);
        testsProcessed.increment(tests);
        return hash;
    }

    /** Result retrieval: much lighter (about 10% of processing cost). */
    public String retrieve(String sampleId, int tests) {
        return work(sampleId, tests, Math.max(1, workPerTest / 10));
    }

    private String work(String seed, int tests, int rounds) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] h = seed.getBytes(StandardCharsets.UTF_8);
            for (int t = 0; t < tests; t++) {
                for (int i = 0; i < rounds; i++) {
                    h = md.digest(h);
                }
            }
            return HexFormat.of().formatHex(h, 0, 8);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}