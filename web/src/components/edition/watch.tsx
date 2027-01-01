import { cash, type Film } from "@/lib/slate";
import { dayLabel, schedule, type Watch } from "@/lib/watch";
import { type Signal, median } from "@/lib/intelligence";
import { Icon } from "./controls";

const notes = [
  "Doomsday is the next direct comparison. Its theatrical run is too recent to use here.",
  "Both earlier releases follow the same characters in the animated series.",
  "The main story resumes after a long break. The Puss in Boots films follow a different lead.",
  "Solo offers a standalone comparison. A numbered saga finale can draw a different audience.",
  "Collision Course is the last main theatrical entry. Streaming spin-offs are excluded.",
  "The Hobbit is a live-action Middle-earth reference. A new story about Gollum has no direct predecessor.",
  "The 2025 live-action film starts this sequence. The current estimate borrows from the animated trilogy.",
  "The third film continues the same theatrical series, but falls outside the gross archive.",
  "Across the Spider-Verse follows the same animated storyline. The budget assumption comes from the first film.",
  "The New Empire continues the crossover. Standalone Godzilla films follow different storylines.",
];
export function ForecastWatch({
  film,
  watch,
  signal,
  now,
}: {
  film: Film;
  watch?: Watch;
  signal?: Signal;
  now: number;
}) {
  if (
    !watch ||
    watch.proxy !== film.borrowed ||
    (signal &&
      (watch.opening !== signal.opening ||
        watch.reference !== signal.reference ||
        watch.related !== signal.related))
  )
    return (
      <small className="watchMissing">
        Continuity and readership checks unavailable for this snapshot.
      </small>
    );
  const prior = film.eligible[0];
  const plan = schedule(watch, now);
  const next = plan.find((p) => p.state === "Pending");
  const last = plan.filter((p) => p.reading).at(-1)?.reading;
  const level = signal?.current.length === 42 ? median(signal.current.slice(-21)) : null;
  const proxy = film.borrowed || watch.related;
  return (
    <section className="watchSection" aria-label="Forecast evidence">
      <div>
        <div className="micro">Franchise continuity</div>
        <h2>
          {watch.related
            ? "Related story"
            : watch.changed
              ? "Newer installment"
              : "Direct predecessor"}
        </h2>
        <p>{notes[film.id]}</p>
        <dl>
          <div>
            <dt>Gross used</dt>
            <dd>
              {prior.title} · {cash(prior.value)}
            </dd>
          </div>
          {watch.changed && (
            <div>
              <dt>{watch.related ? "Related film" : "Latest in line"}</dt>
              <dd>{watch.reference.replace(" (film)", "")}</dd>
            </div>
          )}
          {watch.changed && !watch.related && (
            <div>
              <dt>Gross review</dt>
              <dd>
                {Date.parse(watch.review) > now
                  ? "From " + dayLabel(watch.review)
                  : "Awaiting verified worldwide gross"}
              </dd>
            </div>
          )}
        </dl>
      </div>
      <div>
        <div className="micro">Readership trial</div>
        <h2>
          {last
            ? "Trial estimate · " + cash(last.value)
            : proxy
              ? "Context only"
              : next
                ? "Next deadline · " + dayLabel(next.deadline)
                : "No eligible checkpoint"}
        </h2>
        <p>
          {proxy
            ? "The estimate uses a related series, so readership cannot trigger a trial."
            : last
              ? "This experimental estimate uses sustained readership. The slate stays fixed."
              : next
                ? "Timing follows the first tracked opening on " +
                  dayLabel(watch.opening) +
                  ". The early estimate stays fixed."
                : "No reading was saved before the deadline. The early estimate stands."}
        </p>
        {last && (
          <small>
            {dayLabel(last.issued)} · {last.median.toLocaleString("en-US")} daily views through{" "}
            {dayLabel(last.through)} · {last.peers} comparable films
          </small>
        )}
        {!last && level !== null && signal && (
          <small>
            {level.toLocaleString("en-US")} daily views · 21-day median through{" "}
            {dayLabel(signal.end)} · English Wikipedia
          </small>
        )}
        <details>
          <summary>
            Evidence &amp; dates <Icon name="plus" size={14} />
          </summary>
          <p>
            Each trial starts from the original estimate. It needs a direct series, a verified
            opening schedule, a complete 42-day record and at least 15 historical comparisons at the
            same lead. The last 21 days count, ending four days before each deadline.
          </p>
          <p>
            We compare median readership after accounting for forecast size. A single spike has
            little influence. This test is separate from the screened four-week model.
          </p>
          <dl>
            {plan.map((p) => (
              <div key={p.lead}>
                <dt>{p.lead} days out</dt>
                <dd>
                  {dayLabel(p.deadline)} · {p.reading ? cash(p.reading.value) : p.state}
                </dd>
              </div>
            ))}
          </dl>
          <small>
            Deadlines are midnight UTC at the start of each date. Missed checks stay blank.
          </small>
        </details>
      </div>
    </section>
  );
}
