"use client";

import { TASK_ORDER, UI, taskCopy } from "../content";
import Segmented from "./Segmented";

export default function TaskPicker({ task, onChange }: {
  task: string;
  onChange: (t: string) => void;
}) {
  return (
    <Segmented legend={UI.taskPicker} name="task" cards value={task}
      onChange={onChange}
      options={TASK_ORDER.map((id) => ({
        value: id, label: taskCopy(id).name, sub: taskCopy(id).code,
      }))} />
  );
}
