"use client";

import { TASK_ORDER, UI, taskCopy } from "../content";
import Segmented from "./Segmented";

export default function TaskPicker({ task, onChange, tasks }: {
  task: string;
  onChange: (t: string) => void;
  /** task ids offered (manifest tasks, falling back to the known order) */
  tasks: string[];
}) {
  const ids = tasks.length ? tasks : TASK_ORDER;
  return (
    <Segmented legend={UI.taskPicker} name="task" cards value={task}
      onChange={onChange}
      options={ids.map((id) => ({
        value: id, label: taskCopy(id).name, sub: taskCopy(id).code,
      }))} />
  );
}
