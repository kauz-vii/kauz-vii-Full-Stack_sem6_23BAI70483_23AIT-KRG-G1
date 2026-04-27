import React, { memo, useState } from "react";

const ItemList = memo(function ItemList({ items }) {
  console.log("ItemList rendered");

  return (
    <div className="list-wrapper">
      <h2>1,000 Items</h2>
      <ul className="item-list">
        {items.map((item) => (
          <li key={item.id}>{item.label}</li>
        ))}
      </ul>
    </div>
  );
});

export default function App() {
  const [counter, setCounter] = useState(0);
  const [items] = useState(() =>
    Array.from({ length: 1000 }, (_, i) => ({
      id: i + 1,
      label: `Item ${i + 1}`,
    }))
  );

  return (
    <main className="app-shell">
      <h1>React.memo Re-render Demo</h1>
      <p>
        Counter is unrelated to the list. Click the button and check console logs.
      </p>
      <button type="button" onClick={() => setCounter((v) => v + 1)}>
        Counter: {counter}
      </button>
      <ItemList items={items} />
    </main>
  );
}
