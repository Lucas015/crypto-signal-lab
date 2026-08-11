// eslint-config-next 16 ships native flat config, so it is spread directly.
// Routing it through @eslint/eslintrc's FlatCompat throws
// "Converting circular structure to JSON" on the react plugin.
import coreWebVitals from "eslint-config-next/core-web-vitals";
import typescript from "eslint-config-next/typescript";

const config = [
  { ignores: [".next/**", "node_modules/**", "next-env.d.ts"] },
  ...coreWebVitals,
  ...typescript,
];

export default config;
