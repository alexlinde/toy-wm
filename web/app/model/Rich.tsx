import { GLOSSARY, pieces } from "./glossary";
import Term from "./Term";

/** A text from ./content with its marked terms as buttons that explain
 * them. */
export default function Rich({ text }: { text: string }) {
  return (
    <>
      {pieces(text).map((p, i) => p.term
        ? <Term key={i} id={p.term} words={p.text} entry={GLOSSARY[p.term]} />
        : p.text)}
    </>
  );
}
