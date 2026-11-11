FROM fortio/fortio AS fortio
FROM alpine:3.20
COPY --from=fortio /usr/bin/fortio /usr/bin/fortio
COPY replay.sh /replay.sh
RUN chmod +x /replay.sh
ENTRYPOINT ["/bin/sh", "/replay.sh"]
