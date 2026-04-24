import { useState } from 'react'
import { useForm } from '../hooks/useForm'
import './TaskManager.css'

export function TaskManager() {
  const [tasks, setTasks] = useState([])

  const { values, handleChange, handleSubmit } = useForm(
    {
      title: '',
      priority: 'Medium',
    },
    (task) => {
      setTasks((prev) => [...prev, task])
    }
  )

  return (
    <section className="task-manager">
      <h1>EcoTrack Task Manager</h1>

      <form className="task-form" onSubmit={handleSubmit}>
        <div className="field">
          <label htmlFor="title">Task Title</label>
          <input
            id="title"
            name="title"
            type="text"
            value={values.title}
            onChange={handleChange}
            placeholder="Enter a task title"
            required
          />
        </div>

        <div className="field">
          <label htmlFor="priority">Priority</label>
          <select
            id="priority"
            name="priority"
            value={values.priority}
            onChange={handleChange}
          >
            <option value="Low">Low</option>
            <option value="Medium">Medium</option>
            <option value="High">High</option>
          </select>
        </div>

        <button type="submit" className="submit">
          Add task
        </button>
      </form>

      <div className="task-list">
        <h2>Tasks</h2>
        {tasks.length === 0 ? (
          <p>No tasks yet. Add one above.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Task Title</th>
                <th>Priority</th>
              </tr>
            </thead>
            <tbody>
              {tasks.map((task, index) => (
                <tr key={index}>
                  <td>{task.title}</td>
                  <td>{task.priority}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  )
}
